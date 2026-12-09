# Variant comparison

## main set — {'backend': 'ollama', 'small': 'llama3.2', 'large': 'llama3.2'}

| variant | correct | esc. recall | esc. precision | no-LLM | LLM calls/ticket | tokens/ticket | p50 s | p95 s | errors |
|---|---|---|---|---|---|---|---|---|---|
| **A0** baseline: LLM classify + LLM reply | 94% | 100% | 82% | – | 1.78 | 729 | 5.59 | 7.90 | 0 |
| **A1** rule fast path + templates, A0 fallback | 98% | 89% | 100% | 94% | 0.06 | 14 | 0.00 | 1.56 | 2 |
| **A2** lean prompts, low reasoning, model split | 83% | 78% | 52% | – | 1.73 | 362 | 5.07 | 6.08 | 0 |
| **A4** A2 + verifier + human-in-the-loop | 79% | 72% | 50% | – | 2.02 | 466 | 5.74 | 7.69 | 4 |
| **A3** A4 + RAG examples | 68% | 72% | 45% | – | 2.06 | 763 | 6.09 | 8.71 | 2 |
| **A5** multi-agent harness + learning router (after rounds) | 90% | 61% | 79% | 61% | 0.46 | 122 | 0.01 | 5.66 | 3 |

## heldout set — {'backend': 'ollama', 'small': 'llama3.2', 'large': 'llama3.2'}

| variant | correct | esc. recall | esc. precision | no-LLM | LLM calls/ticket | tokens/ticket | p50 s | p95 s | errors |
|---|---|---|---|---|---|---|---|---|---|
| **A0** baseline: LLM classify + LLM reply | 88% | 100% | 90% | – | 1.80 | 816 | 5.55 | 7.41 | 2 |
| **A1** rule fast path + templates, A0 fallback | 90% | 78% | 100% | 82% | 0.24 | 95 | 0.00 | 3.74 | 2 |
| **A2** lean prompts, low reasoning, model split | 73% | 89% | 57% | – | 1.70 | 424 | 5.33 | 7.23 | 5 |
| **A4** A2 + verifier + human-in-the-loop | 71% | 78% | 50% | – | 2.07 | 570 | 6.39 | 8.75 | 5 |
| **A3** A4 + RAG examples | 67% | 89% | 57% | – | 2.09 | 851 | 6.16 | 9.61 | 5 |
| **A5** multi-agent harness + learning router (after rounds) | 80% | 67% | 75% | 51% | 0.68 | 191 | 0.01 | 7.70 | 4 |
| **A6** A5 + RAG, trained on main, tested on held-out | 80% | 78% | 78% | 46% | 0.74 | 326 | 2.72 | 7.56 | 5 |
