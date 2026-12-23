# py-llm-eval-harness

## English
**Senior Python / AI Engineering project** implementing an asynchronous (`asyncio`) golden-dataset evaluation harness for LLM prompts. Measures exact match, keyword recall, groundedness against source context, latency, and estimated token cost, then renders an XSS-safe standalone HTML report.

### Features
- Bounded `asyncio.Semaphore` concurrent evaluation runner
- Exact match, keyword recall, and context groundedness scorers
- Latency & USD cost aggregation
- XSS-safe standalone HTML report generator

### Run Tests
```bash
python -m unittest -v
```

---

## Português
**Projeto Sênior Python / Engenharia de IA** que implementa um harness assíncrono (`asyncio`) para avaliação de prompts de LLM contra datasets golden. Mede exact match, recall de palavras-chave, groundedness em relação ao contexto, latência e custo estimado, gerando relatório HTML seguro contra XSS.

### Funcionalidades
- Executor concorrente com `asyncio.Semaphore`
- Métricas de exact match, recall de keywords e groundedness
- Agregação de latência e custo em USD
- Relatório HTML standalone com escape XSS

### Executar Testes
```bash
python -m unittest -v
```
