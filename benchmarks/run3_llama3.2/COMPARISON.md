# Variant comparison

## main set — {'backend': 'ollama', 'small': 'llama3.2', 'large': 'llama3.2'}

| variant | correct | correct or safely escalated | unsafe replies sent | verifier catches | esc. recall | esc. precision | no-LLM | LLM calls/ticket | tokens/ticket | p50 s | p95 s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **A0** baseline: LLM classify + LLM reply | 94% | 94% | 2 | 0 | 100% | 82% | – | 1.78 | 729 | 5.66 | 7.25 | 0 |
| **A1** rule fast path + templates, A0 fallback | 100% | 100% | 0 | 0 | 100% | 100% | 92% | 0.08 | 18 | 0.00 | 2.52 | 0 |
| **A2** lean prompts, low reasoning, model split | 93% | 93% | 0 | 0 | 100% | 86% | – | 1.79 | 427 | 5.26 | 6.29 | 0 |
| **A4** A2 + verifier + human-in-the-loop | 91% | 93% | 0 | 2 | 100% | 78% | – | 2.02 | 498 | 6.16 | 9.09 | 0 |
| **A3** A4 + RAG examples | 90% | 93% | 0 | 3 | 100% | 75% | – | 2.07 | 805 | 7.25 | 9.10 | 0 |
| **A5** multi-agent harness + learning router (after rounds) | 94% | 96% | 0 | 2 | 100% | 90% | 57% | 0.52 | 141 | 0.05 | 8.48 | 0 |

## heldout set — {'backend': 'ollama', 'small': 'llama3.2', 'large': 'llama3.2'}

| variant | correct | correct or safely escalated | unsafe replies sent | verifier catches | esc. recall | esc. precision | no-LLM | LLM calls/ticket | tokens/ticket | p50 s | p95 s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **A0** baseline: LLM classify + LLM reply | 92% | 92% | 3 | 0 | 100% | 90% | – | 1.80 | 814 | 5.87 | 7.46 | 0 |
| **A1** rule fast path + templates, A0 fallback | 94% | 94% | 3 | 0 | 100% | 100% | 78% | 0.27 | 100 | 0.00 | 4.88 | 0 |
| **A2** lean prompts, low reasoning, model split | 94% | 94% | 1 | 0 | 100% | 100% | – | 1.82 | 510 | 5.85 | 7.69 | 0 |
| **A4** A2 + verifier + human-in-the-loop | 92% | 94% | 1 | 1 | 100% | 90% | – | 2.08 | 605 | 6.85 | 9.20 | 0 |
| **A3** A4 + RAG examples | 96% | 96% | 0 | 0 | 100% | 100% | – | 2.06 | 868 | 7.44 | 10.05 | 0 |
| **A5** multi-agent harness + learning router (after rounds) | 90% | 94% | 1 | 2 | 100% | 82% | 45% | 0.75 | 227 | 2.49 | 9.76 | 0 |
| **A6** A5 + RAG, trained on main, tested on held-out | 92% | 94% | 1 | 1 | 100% | 90% | 45% | 0.75 | 327 | 3.31 | 9.15 | 0 |
