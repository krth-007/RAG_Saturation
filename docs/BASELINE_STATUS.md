# Baseline status

## Stop-RAG
Official implementation exists at https://github.com/chosolbee/Stop-RAG. The official repository states that its experiments were run on 4 H100 GPUs and supports MuSiQue, HotpotQA and 2WikiMultiHopQA with Contriever/BM25 retrieval. The complete paper-level run is therefore kept external to this lightweight dissertation codebase.

## TASR
The 2026 TASR paper states that it has public code and uses repeated normalized answers plus an isotonically calibrated logit margin. The present code includes an `answer_stability_proxy`, not the calibrated logit-margin rule. Run official TASR code for a paper-level reproduction.
