# Rattle MCP stream relay (experimental)

A bounded local transport for the existing MCP HTTP stream, not a new OAuth or
MCP server. A trusted local HTTP ingress connects via a private Unix socket.
Rattle moves bytes in both directions to a fixed loopback HTTP origin. The
existing gateway still owns discovery, sign-in, sessions and tool permissions.
The relay does not parse HTTP, rewrite credentials or identity headers, retry
requests, cache responses, or buffer whole bodies. SSE remains incremental.

## Trust boundary

- Keep TLS and access policy in the established gateway. The origin must
  independently enforce its policy. Never point the relay at a listener that
  trusts all localhost peers.
- Use a fresh mode-0700 directory owned by the intended service account, with
  trusted parent directories. The relay cannot distinguish clients sharing a
  UID. It never listens on TCP. It never replaces an existing socket path.
- The origin sees a local peer, not the original address. Evaluate any client
  IP policy before this hop. Do not trust client-supplied identity or address
  headers just because the connection is local.
- The relay admits at most 64 connections, with two 16 KiB buffers per
  connection. At capacity new sockets are closed rather than retried. Set idle
  timeout above the origin's SSE keepalive interval.
- This is an unproved Linux staging build, not a production recommendation
  or a claim about the HTTP parser, OAuth, TLS, the compiler or Linux.

## Build and reproduce

Pass the compiler, its compatible Rattle source directory, and the directory
containing the matching built .rti interfaces. The lab used Rattle source
a1fcbbde3998bcfded484ad5845cb13f01453dd1 and compiler SHA-256
31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a.

    export RATTLE_COMPILER=/path/to/compiler
    export RATTLE_ROOT=/path/to/rattle
    export RATTLE_STDLIB_DIR=/path/to/interfaces
    bash build.sh ./rattle-mcp-relay
    python3 test_transport.py ./rattle-mcp-relay

To run a lab instance, create a fresh private directory with mktemp -d, then
run ./rattle-mcp-relay PRIVATE_DIRECTORY 8080 150 with an existing authenticated
origin on loopback port 8080. Send HTTP via PRIVATE_DIRECTORY/relay.sock.
An ingress must preserve unbuffered SSE and disable automatic request replay.

The published smoke test uses a toy origin, not an OAuth implementation. It
checks origin denials, byte parity, incremental SSE, exactly-once tool delivery
on a live socket, half-close propagation and idle timeout. Real sign-in and
full gateway policy must be independently checked in staging.

An isolated gateway compatibility run also passed 37 selected checks, including
OAuth authorization-code login with PKCE, anonymous denial, MCP sessions and
tool calls, ordered and unbuffered SSE, an 8 MB tool reply and a quiet stream
lasting over 80 seconds. It did not use a live tenant or test the existing
gateway's 355-stream load target. No production service was changed.
