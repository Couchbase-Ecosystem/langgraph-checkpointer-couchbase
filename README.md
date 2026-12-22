# LangGraph Checkpoint Couchbase

A Couchbase implementation of the LangGraph `CheckpointSaver` interface that enables persisting agent state and conversation history in a Couchbase database.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This package provides a seamless way to persist LangGraph agent states in Couchbase, enabling:
- State persistence across application restarts
- Retrieval of historical conversation steps
- Continued conversations from previous checkpoints
- Both synchronous and asynchronous interfaces

## Installation

```bash
pip install langgraph-checkpointer-couchbase
```

The [Quick Start](#quick-start) agent also uses LangChain, LangChain OpenAI and python-dotenv. They are not needed by the saver itself; install them with the `examples` extra:

```bash
pip install "langgraph-checkpointer-couchbase[examples]"
```

## Requirements

- Python 3.11+
- Couchbase Server (7.0+ recommended; 8.5+ for [JWT authentication](#jwt-authentication))
- Couchbase Python SDK 4.6.4+ (below 5)
- LangGraph 1.2.15+, with `langgraph-checkpoint` 4.3+ (below 5)

## Prerequisites

- A running Couchbase cluster
- A bucket created for storing checkpoints
- Appropriate credentials with read/write access

## Quick Start

First, set up your agent tools and model:

```python
from typing import Literal
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def get_weather(city: Literal["nyc", "sf"]):
    """Use this to get weather information."""
    if city == "nyc":
        return "It might be cloudy in nyc"
    elif city == "sf":
        return "It's always sunny in sf"
    else:
        raise AssertionError("Unknown city")


tools = [get_weather]
model = ChatOpenAI(model="gpt-5-mini", temperature=0)
```

### Synchronous Usage

```python
import os
from langgraph_checkpointer_couchbase import CouchbaseSaver
from langchain.agents import create_agent

with CouchbaseSaver.from_conn_info(
        cb_conn_str=os.getenv("CB_CLUSTER") or "couchbase://localhost",
        cb_username=os.getenv("CB_USERNAME") or "Administrator",
        cb_password=os.getenv("CB_PASSWORD") or "password",
        bucket_name=os.getenv("CB_BUCKET") or "test",
        scope_name=os.getenv("CB_SCOPE") or "langgraph",
    ) as checkpointer:
    # Create the agent with checkpointing
    graph = create_agent(model, tools=tools, checkpointer=checkpointer)
    
    # Configure with a unique thread ID
    config = {"configurable": {"thread_id": "1"}}
    
    # Run the agent
    res = graph.invoke({"messages": [("human", "what's the weather in sf")]}, config)
    
    # Retrieve checkpoints
    latest_checkpoint = checkpointer.get(config)
    latest_checkpoint_tuple = checkpointer.get_tuple(config)
    checkpoint_tuples = list(checkpointer.list(config))

    print(latest_checkpoint)
    print(latest_checkpoint_tuple)
    print(checkpoint_tuples)
```

### Asynchronous Usage

```python
import os
from acouchbase.cluster import Cluster as ACluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions
from langgraph_checkpointer_couchbase import AsyncCouchbaseSaver
from langchain.agents import create_agent

auth = PasswordAuthenticator(
    os.getenv("CB_USERNAME") or "Administrator",
    os.getenv("CB_PASSWORD") or "password",
)
options = ClusterOptions(auth)
cluster = await ACluster.connect(os.getenv("CB_CLUSTER") or "couchbase://localhost", options)

bucket_name = os.getenv("CB_BUCKET") or "test"
scope_name = os.getenv("CB_SCOPE") or "langgraph"

async with AsyncCouchbaseSaver.from_cluster(
        cluster=cluster,
        bucket_name=bucket_name,
        scope_name=scope_name,
    ) as checkpointer:
    # Create the agent with checkpointing
    graph = create_agent(model, tools=tools, checkpointer=checkpointer)
    
    # Configure with a unique thread ID
    config = {"configurable": {"thread_id": "2"}}
    
    # Run the agent asynchronously
    res = await graph.ainvoke(
        {"messages": [("human", "what's the weather in nyc")]}, config
    )

    # Retrieve checkpoints asynchronously
    latest_checkpoint = await checkpointer.aget(config)
    latest_checkpoint_tuple = await checkpointer.aget_tuple(config)
    checkpoint_tuples = [c async for c in checkpointer.alist(config)]

    print(latest_checkpoint)
    print(latest_checkpoint_tuple)
    print(checkpoint_tuples)

# Close the cluster when done
await cluster.close()
```

### Managing Threads

Both savers can delete, copy and prune threads. Each method covers every namespace of a thread. The async saver's versions have an `a` prefix (`adelete_thread`, `acopy_thread`, `aprune`, `adelete_for_runs`).

```python
checkpointer.delete_thread("1")                          # delete a conversation
checkpointer.copy_thread("1", "1-fork")                  # fork it: full history, ids and parents kept
checkpointer.prune(["1"], strategy="keep_latest")        # keep only the latest checkpoint per namespace
checkpointer.prune(["1"], strategy="delete")             # same as delete_thread
checkpointer.delete_for_runs(["run-id"])                 # delete the checkpoints a run wrote
```

None of them needs an extra role: the saver finds documents with SQL++ (`query_select`) and writes or removes them by key (`data_writer`). Deleting, copying or pruning a thread that doesn't exist does nothing.

- `prune(strategy="keep_latest")` keeps each namespace's latest checkpoint and its pending writes. The kept checkpoint's `parent_config` then names a deleted checkpoint. Don't prune graphs that use LangGraph's beta `DeltaChannel`, which rebuilds values from older checkpoints. If a prune is interrupted, run it again to finish.
- `delete_for_runs` finds a run's checkpoints by the `run_id` in their metadata, which LangGraph's server sets (otherwise, pass it in `config["metadata"]`). It works for checkpoints written by 2.2.0 and later, which store `run_id` as a field. Older checkpoints are not found. The lookup scans the recommended thread index, so it needs no other index, but it reads the whole index: use it for occasional clean-up, not on every step.

## JWT Authentication

Couchbase Server 8.5 and later accept JSON Web Tokens from an identity provider configured on the cluster. Both savers support them.

Pass the token to `from_conn_info` instead of a username and password:

```python
with CouchbaseSaver.from_conn_info(
        cb_conn_str="couchbases://localhost",
        cb_jwt_token=token,
        bucket_name="test",
        scope_name="langgraph",
    ) as checkpointer:
    ...
```

`AsyncCouchbaseSaver.from_conn_info` takes the same argument. Pass either `cb_jwt_token`, or `cb_username` and `cb_password`; passing both or neither raises `ValueError`.

You can also connect the cluster yourself with `JwtAuthenticator` and use `from_cluster`:

```python
from couchbase.auth import JwtAuthenticator

cluster = await ACluster.connect("couchbases://localhost", ClusterOptions(JwtAuthenticator(token)))
async with AsyncCouchbaseSaver.from_cluster(cluster=cluster, bucket_name="test", scope_name="langgraph") as checkpointer:
    ...
```

### Refreshing the token

The saver does not fetch or refresh tokens. Get a new token from your identity provider before the current one expires and pass it to `update_jwt_token`. Open connections re-authenticate with the new token, and the saver keeps working without reconnecting:

```python
checkpointer.update_jwt_token(new_token)
```

`update_jwt_token` is synchronous on both savers. It works whichever way the saver was built, as long as the cluster uses a JWT; on a cluster that uses a username and password, the Couchbase SDK raises `InvalidArgumentException`.

### Errors

The saver passes the Couchbase SDK's exceptions through unchanged:

- An invalid or expired token at connect time raises `couchbase.exceptions.AuthenticationException` from `from_conn_info`, or from `Cluster(...)` / `ACluster.connect(...)` if you connect yourself.
- `update_jwt_token` doesn't validate the token. If the new token is rejected, the next operation fails: writes with `RequestCanceledException`, queries with `AuthenticationException`. Calling `update_jwt_token` again with a valid token recovers without reconnecting.

### Roles

The user the token maps to needs these roles on the bucket:

- `data_reader` and `data_writer`, to read and write checkpoints
- `query_select`, to look checkpoints up and list them

The saver tries to create its two collections when it starts. To let it, also grant `scope_admin` (Manage Scopes) on the bucket. Without it, create the `checkpoints` and `checkpoint_writes` collections ahead of time: the saver then uses them, and raises `MissingCollectionsError`, naming the missing collections, if they don't exist.

### TLS

Use a `couchbases://` connection string. The data service accepts token login only over TLS: with `couchbase://`, connecting fails with `AuthenticationException`, and the SDK log says `Unsupported mechanism`. `from_conn_info` emits a `UserWarning` when `cb_jwt_token` is used without a `couchbases://` connection string. Configure the cluster's CA certificate as usual, for example with `ClusterOptions(..., trust_store_path=...)`.

The cluster fetches the identity provider's signing keys itself. In production, use an `https://` endpoint for them, so the keys can't be tampered with in transit.

## Recommended Indexes

The saver creates the `checkpoints` and `checkpoint_writes` collections on first use, but not indexes. Without them, queries fall back to sequential scans, which are slow on large collections and may not return a checkpoint written immediately before. Create these indexes once per scope (replace `test` and `langgraph` with your bucket and scope):

```sql
CREATE INDEX idx_checkpoints_thread IF NOT EXISTS
  ON `test`.`langgraph`.`checkpoints`(thread_id, checkpoint_ns, checkpoint_id);
CREATE INDEX idx_checkpoint_writes_thread IF NOT EXISTS
  ON `test`.`langgraph`.`checkpoint_writes`(thread_id, checkpoint_ns, checkpoint_id);
```

## Prepared Statements and Plan Stability

The saver runs the same few SQL++ queries on every agent step: load the latest checkpoint, load its pending writes, and list checkpoints. It runs them as prepared statements (`QueryOptions(adhoc=False)`): the SDK prepares each statement once and then executes it by name, so the Query Service doesn't plan the query again on every step.

Prepared statements also let Couchbase Server's query plan stability save and reuse the saver's known-good plans in every capture mode, including the mode that captures prepared statements only. That protects agent runs against a plan regression after a server upgrade.

Each query shape is one prepared statement. Values, including `limit`, are passed as parameters, so the number of prepared statements doesn't grow with threads or limits; `list()` with and without `before` gives one more shape. Metadata is stored encoded, so `list(filter=...)` matches it in Python after the query, the same way as LangGraph's in-memory saver: a filter never changes the statement. The [recommended indexes](#recommended-indexes) still matter: prepared statements reuse a plan, they don't make a bad one fast.

The database user needs no extra roles: `query_select` covers preparing and executing these statements.

## Configuration Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| CB_CLUSTER | Couchbase connection string | couchbase://localhost |
| CB_USERNAME | Username for Couchbase | Administrator |
| CB_PASSWORD | Password for Couchbase | password |
| CB_BUCKET | Bucket to store checkpoints | test |
| CB_SCOPE | Scope within bucket | langgraph |

## Running the Tests

The checkpointer tests run against a live Couchbase cluster and do not need an LLM. Create the bucket, scope, and the [recommended indexes](#recommended-indexes) first, then:

```bash
pip install -e . pytest pytest-asyncio
export CB_CLUSTER=couchbase://localhost CB_USERNAME=Administrator CB_PASSWORD=password CB_BUCKET=test CB_SCOPE=langgraph
pytest tests/test_checkpointer.py
```

`tests/test_conformance.py` runs LangGraph's [checkpointer conformance suite](https://pypi.org/project/langgraph-checkpoint-conformance/) against `AsyncCouchbaseSaver`. It creates and drops its own collections, so the user needs to be able to create collections and indexes:

```bash
pip install "langgraph-checkpoint-conformance==0.0.3"
pytest tests/test_conformance.py -s   # -s prints the conformance report
```

`tests/test_documents.py` covers the document and query layout shared by both savers, and `tests/test_auth.py` covers authentication and collection setup. Both run without a cluster:

```bash
pytest tests/test_documents.py tests/test_auth.py
```

### JWT tests

The JWT tests need Couchbase Server 8.5+ and are not run in CI. `scripts/jwt_harness.py` sets up a local cluster to accept test tokens. It changes cluster-wide JWT settings, so use it only on a local cluster you own:

```bash
export COUCHBASE_ADMIN_USERNAME=Administrator COUCHBASE_ADMIN_PASSWORD=password
# Token login needs TLS; tls_verify=none is for a local cluster's self-signed certificate only.
export CB_CLUSTER='couchbases://localhost?tls_verify=none' CB_BUCKET=test CB_SCOPE=langgraph
python scripts/jwt_harness.py setup --bucket test
eval "$(python scripts/jwt_harness.py token --export)"   # sets COUCHBASE_JWT_TOKEN
python scripts/jwt_harness.py check                      # quick smoke test
pytest tests/test_jwt.py tests/test_checkpointer.py      # test_checkpointer.py adds its JWT cases
python scripts/jwt_harness.py teardown                   # restore the cluster's JWT settings
```

The harness keeps its signing secret in `.jwt-harness/`, which is git-ignored. Don't commit it or the tokens it prints.

If the cluster already has an HS256 issuer whose shared secret you know, reuse it instead of registering a new one: `setup --existing-issuer <issuer name> --secret-file <path>`. The cluster's JWT settings are then left unchanged; `teardown` removes only the test users. You can also run `tests/test_checkpointer.py` with a token from your identity provider in `COUCHBASE_JWT_TOKEN`; `tests/test_jwt.py` needs the harness, because it signs its own tokens.

The end-to-end agent example in `tests/agent_e2e_test.py` additionally requires the `examples` extra and `OPENAI_API_KEY`:

```bash
pip install -e ".[examples]"
python tests/agent_e2e_test.py
```

## Usage Data

This product automatically collects usage and performance data (such as product name and version) and browser information (such as IP address) (collectively, "Usage Data"). Couchbase uses Usage Data, along with other data you may provide to Couchbase (such as your user name or email address), to develop and improve our products as well as inform our sales and marketing programs. We do not access or collect any data you store in Couchbase products. We use Usage Data to understand aggregate usage patterns and make our products more useful to you.  For more information on how Couchbase collects, protects, and processes information, please refer to the Couchbase Privacy Policy viewable at https://www.couchbase.com/privacy-policy.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
---

## 📢 Support Policy

We truly appreciate your interest in this project!  
This project is **community-maintained**, which means it's **not officially supported** by our support team.

If you need help, have found a bug, or want to contribute improvements, the best place to do that is right here — by [opening a GitHub issue](https://github.com/Couchbase-Ecosystem/langgraph-checkpointer-couchbase/issues).  
Our support portal is unable to assist with requests related to this project, so we kindly ask that all inquiries stay within GitHub.

Your collaboration helps us all move forward together — thank you!
