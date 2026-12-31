#!/bin/bash

curl -s http://localhost:25207/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/workspace/llm_model",
    "messages": [
      {"role": "user", "content": "請原封不動重複以下文字，不要解釋：こんにちは、ありがとうございます。"}
    ],
    "temperature": 0,
    "max_tokens": 64
  }' | jq -r '.choices[0].message.content'
