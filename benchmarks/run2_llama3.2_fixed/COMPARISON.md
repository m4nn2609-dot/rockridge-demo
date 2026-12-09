# Variant comparison

## main set — {'backend': 'ollama', 'small': 'llama3.2', 'large': 'llama3.2'}

| variant | correct | esc. recall | esc. precision | no-LLM | LLM calls/ticket | tokens/ticket | p50 s | p95 s | errors |
|---|---|---|---|---|---|---|---|---|---|
| **A0** baseline: LLM classify + LLM reply | 94% | 100% | 82% | – | 1.78 | 729 | 5.59 | 7.90 | 0 |
| **A1** rule fast path + templates, A0 fallback | 98% | 89% | 100% | 94% | 0.06 | 14 | 0.00 | 1.56 | 2 |
| **A2** lean prompts, low reasoning, model split | 93% | 78% | 82% | – | 1.83 | 433 | 5.40 | 6.37 | 0 |
| **A4** A2 + verifier + human-in-the-loop | 92% | 78% | 78% | – | 2.02 | 495 | 5.82 | 7.91 | 0 |
| **A3** A4 + RAG examples | 90% | 78% | 70% | – | 2.07 | 802 | 6.35 | 8.98 | 0 |
| **A5** multi-agent harness + learning router (after rounds) | 94% | 78% | 88% | 63% | 0.47 | 125 | 0.02 | 7.97 | 0 |

## heldout set — {'backend': 'ollama', 'small': 'llama3.2', 'large': 'llama3.2'}

| variant | correct | esc. recall | esc. precision | no-LLM | LLM calls/ticket | tokens/ticket | p50 s | p95 s | errors |
|---|---|---|---|---|---|---|---|---|---|
| **A0** baseline: LLM classify + LLM reply | 88% | 100% | 90% | – | 1.80 | 816 | 5.55 | 7.41 | 2 |
| **A1** rule fast path + templates, A0 fallback | 90% | 78% | 100% | 82% | 0.24 | 95 | 0.00 | 3.74 | 2 |
| **A2** lean prompts, low reasoning, model split | 94% | 89% | 100% | – | 1.84 | 515 | 5.99 | 7.61 | 0 |
| **A4** A2 + verifier + human-in-the-loop | 92% | 89% | 89% | – | 2.08 | 605 | 6.38 | 8.96 | 0 |
| **A3** A4 + RAG examples | 94% | 100% | 90% | – | 2.10 | 895 | 8.12 | 11.99 | 0 |
| **A5** multi-agent harness + learning router (after rounds) | 88% | 89% | 80% | 41% | 0.82 | 244 | 2.89 | 9.91 | 0 |
| **A6** A5 + RAG, trained on main, tested on held-out | 88% | 100% | 75% | 41% | 0.80 | 359 | 2.63 | 9.32 | 0 |
