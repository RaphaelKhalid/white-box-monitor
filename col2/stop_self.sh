#!/bin/bash
# Stops this pod through the routes the pod key can use. Retries until the container dies.
P=$RUNPOD_POD_ID; K=$RUNPOD_API_KEY
while true; do
  echo "$(date -u +%T) graphql podStop"
  curl -s -m 20 -H 'Content-Type: application/json' -H "Authorization: Bearer $K" https://api.runpod.io/graphql -d "{\"query\":\"mutation{podStop(input:{podId:\\\"$P\\\"}){id desiredStatus}}\"}"; echo
  curl -s -m 20 -X POST -H 'Content-Type: application/json' -H "Authorization: Bearer $K" https://api.runpod.io/v2/pods/$P/action -d '{"action":"stop"}'; echo
  runpodctl stop pod $P
  sleep 30
done
