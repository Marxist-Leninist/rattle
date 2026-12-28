#!/bin/sh
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# ./run.sh serve keeps the server running until Ctrl-C.
cd "$(dirname "$0")" || exit
. ../common.sh
prepare
environment=OPENSSL_CONF=/dev/null
url=https://localhost:8443/

echo "Making a key and a certificate."
run "$root/usr/bin/openssl" req -x509 -newkey ec -pkeyopt group:P-256 -noenc \
  -subj /CN=localhost -addext subjectAltName=DNS:localhost \
  -keyout work/out/key.pem -out work/out/cert.pem

# Whether process $1 descends from this script. The guest writes work/out/pid, so it may name any process.
of_this_run() {
  case $1 in '' | 0* | *[!0-9]*) return 1 ;; esac
  process=$1
  while :; do
    process=$(awk '$1 == "PPid:" { print $2 }' "/proc/$process/status" 2> /dev/null) || return 1
    case $process in
      "$$") return 0 ;;
      '' | 0) return 1 ;;
    esac
  done
}

# Stops the server, if work/out/pid names a process of this run.
stop() {
  pid=$(cat work/out/pid)
  if of_this_run "$pid"; then
    kill "$pid"
  else
    echo "work/out/pid names no process of this run, so nothing was stopped."
  fi
}

# Waits for the server, fetches the page and, unless serving, stops the server.
client() {
  until [ -s work/out/pid ]; do kill -0 $$ 2> /dev/null; sleep 1; done
  [ "$1" = serve ] || trap stop EXIT
  curl -q -sS --connect-timeout 3600 --noproxy '*' --compressed --cacert work/out/cert.pem $url | expect
  [ "$1" != serve ] || echo "Serving $url until Ctrl-C."
}

echo "Starting nginx."
client "${1:-}" &
# Started by root, nginx would look for the user nobody.
[ "$(id -u)" = 0 ] && user='user root;' || user=
options=--net
run "$root/usr/sbin/nginx" -p "$here" -c nginx.conf -g "$user"
wait $!
