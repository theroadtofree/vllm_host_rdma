# LWD Frontend Attachment

`vllm/entrypoints/openai/lwd/frontend_attach.py` gives several edge instances
their own API frontends while sharing one engine. The attachment is declared
entirely in the topology yaml: there is no command-line form
(`--api-server-rpc-port` / `--api-server-attach` are retired).

```yaml
edges:
  - id: 0
    api: {rpc_port: "135.130.1.2:8100"}   # primary: launches the engine and
                                          # accepts the other frontends
    dp: [{dp_idx: 0, addr: 135.130.1.2}]
  - id: 1
    api: {attach: "135.130.1.2:8100"}     # frontend attaches to edge 0's engine
    dp: [{dp_idx: 0, addr: 135.130.1.2}]
  - id: 2
    dp: [{dp_idx: 0, addr: 135.130.1.2}]  # no api block = own API server
```

A **shared edge engine exists only in `scene: edge_share`**: every logical edge
is a frontend of the one engine whose primary is edge 0. Static `edge_share`
requires edge 0 to declare `api.rpc_port`; other edges may omit an `api` block
and run their own API server. In every other scene each instance runs its own
independent engine, and `rpc_port` / `attach` are rejected outright on both
data planes.

`edges[].api.rpc_port` names the primary's registration endpoint (it must be
declared by edge 0); it accepts the frontends of every edge whose
`api.attach` equals that endpoint. `api.attach` sends this instance's frontend
to that primary instead of launching a second API server. Exactly one of the
two fields may be set, `api` is edge-only, every `rpc_port` has one owner and
every `attach` must resolve to a declared `rpc_port`
(`LwdTopology._validate_api`). Dynamic-membership `edge_share` has no static
edge inventory and is excluded from the mandatory primary check.

The primary edge is client index 0 and is the only command that launches
engines. Each attached edge runs one API-server child and registers with the
primary. The `api` block configures frontend attachment; it never decides
which engine serves an instance — that is fixed by the scene.

## Handshake

The attachment control channel is separate from the LWD engine control plane.
It carries msgpack dictionaries over a ZMQ ROUTER/DEALER connection:

1. The non-primary frontend sends `LWD_FRONTEND_ATTACH` with its edge-derived
   `client_index`, explicit engine-affecting configuration, API listen address,
   and pid. The primary rejects an invalid or duplicate index, incompatible
   configuration, or an API listen-address conflict. Local listen, HTTP
   transport, and attachment plumbing options are excluded from comparison;
   serving-only options are inherited when not explicitly set by the child.
2. `LWD_FRONTEND_ACCEPT` returns the topology-derived client count, the primary
   stats-update address, and inheritable frontend arguments.
3. The child starts its ordinary API server with ephemeral native input/output
   endpoints, then sends their actual bound addresses in
   `LWD_FRONTEND_ENDPOINTS`.
4. The primary validates and records those addresses and answers
   `LWD_FRONTEND_BARRIER`. Errors at any stage use `LWD_FRONTEND_ERROR`.

The client index and count come from the resolved LWD topology, not process
start order. `--api-server-count` must equal the number of instances served by
that shared engine.

## Startup barrier

The primary starts only local frontend index 0. While the
`launch_core_engines` context is still open, it collects every other index's
native ROUTER/PULL endpoints and writes them into the shared engine address
arrays. It also fails registration if an engine process exits, and times out
with the missing client indices. Leaving the context then performs the native
engine handshake with the complete frontend set. Thus no engine handshake can
pass before all required frontends are registered.

## `client_index` output routing

The native request path already stamps each request with its originating
`request.client_index`. LWD does not add a second frontend-routing protocol:
engine output is sent through the output socket at that same index, returning
it to the frontend that accepted the request. The primary always occupies slot
0; attached frontends occupy their topology edge IDs in slots 1 through N-1.
