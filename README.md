# PlagioLab

MVP local para comparar documentos e organizar evidências de similaridade textual. O núcleo combina fingerprints lexicais, TF-IDF, BM25, distância de edição, divergência de Jensen–Shannon e sinais estilométricos. A saída é JSON, com trechos alinhados e alertas por seção.

> **Interpretação responsável:** o MVP produz um índice heurístico de risco/similaridade, não uma probabilidade calibrada de plágio. Similaridade não prova cópia: citações legítimas, frases comuns e referências podem coincidir. Uma probabilidade de 0–100% só deve ser publicada depois de treinar e validar um modelo com corpus rotulado, representativo do idioma e área, sem vazamento entre treino e teste.

## O que faz

- Lê `.txt`, `.docx` e `.pdf`.
- Separa referências e citações/recuos reconhecíveis para reduzir falsos positivos.
- Compara cada parágrafo suspeito com documentos de referência usando n-gramas, Winnowing determinístico, Jaccard, stemming Snowball para português, Levenshtein, TF-IDF/cosseno, BM25 e Jensen–Shannon.
- Calcula uma pontuação heurística explicável e classifica risco em baixo, suspeita ou alto.
- Sinaliza mudanças internas de estilo com estatísticas por bloco (TTR, tamanho de sentenças e palavras funcionais).
- Opcionalmente usa embeddings semânticos via `sentence-transformers`.
- Exporta um relatório JSON com as passagens mais relevantes.

## Instalação

Requer Python 3.10 ou superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e .
```

Para análise semântica opcional:

```bash
pip install -e ".[embeddings]"
```

Na primeira execução, `sentence-transformers` poderá baixar o modelo multilíngue configurado. Para ambientes sem rede, deixe embeddings desligados.

## Uso

```bash
plagiolab analyze suspeito.docx --reference fonte1.pdf --reference fonte2.txt --output relatorio.json
```

Para experimentar sem instalar o comando:

```bash
python -m plagio_lab.cli analyze suspeito.docx --reference fonte.pdf --output relatorio.json
```

Use apenas fontes que você tem autorização para analisar. Os documentos são processados localmente; a ferramenta não envia arquivos para serviços externos.

## Arquitetura

```text
PDF/DOCX/TXT
    ↓ extração + preservação de parágrafos
normalização + exclusão conservadora de citações/referências
    ↓
segmentação em parágrafos
    ├── fingerprints: word/char n-gramas, Jaccard, Levenshtein
    ├── estatística: TF-IDF/cosseno, BM25, Jensen–Shannon
    ├── semântica opcional: embeddings multilíngues
    └── autoria: TTR, sentenças e palavras funcionais por bloco
    ↓
índice heurístico + classificação de risco + JSON auditável
```

### Limites de citações

São ignorados blocos após títulos comuns de referências/bibliografia e trechos entre aspas quando o sinal é explícito. No DOCX, recuos podem ser reconhecidos; PDF e texto simples perdem parte dessa formatação durante a extração. A heurística é deliberadamente conservadora: ela pode deixar uma citação passar ou remover texto legítimo. O relatório registra quantos segmentos foram excluídos.

## Métricas e pontuação

As métricas lexicais são calculadas por pares de parágrafos. Jaccard mede a interseção de conjuntos de n-gramas; Levenshtein normalizada é `1 − distância / max(comprimentos)`; TF-IDF usa similaridade de cosseno; BM25 prioriza termos raros e comprimento do segmento; Jensen–Shannon compara distribuições de unigramas. A camada semântica é opcional.

A pontuação combina os sinais disponíveis, com pesos documentados no código e normalização dos pesos quando embeddings não estão instalados. Faixas padrão: `0–24` baixo, `25–64` suspeita de paráfrase/reaproveitamento estrutural e `65–100` alta similaridade direta. Esses cortes são **heurísticos**, não limites universais nem decisão disciplinar. Devem ser calibrados em corpus rotulado e revisados por pessoa especialista.

Entropia e a perplexidade unigramática aproximada (`2 ** entropia`) dependem da distribuição do texto e são usadas apenas como diagnóstico descritivo. Não substituem perplexidade de um modelo de linguagem e não demonstram plágio. Mudança estilométrica pode decorrer de gênero textual, revisão, citação, coautoria ou mudança de assunto; também não prova autoria diferente nem uso de IA. POS-tagging e lematização contextual com spaCy são extensões recomendadas; o MVP evita fingir que uma análise gramatical rasa é um classificador de autoria.

## Formato de saída

O relatório inclui `global_risk_score`, `calibrated_plagiarism_probability` (nulo neste MVP), `risk_class`, métricas agregadas, comparações por fonte, trechos suspeitos e alertas estilométricos. A probabilidade permanece `null` até existir modelo treinado e validado; não se converte artificialmente o índice heurístico em “probabilidade”.

Exemplo resumido:

```json
{
  "global_risk_score": 31.42,
  "calibrated_plagiarism_probability": null,
  "risk_class": "suspeita_parafrase_ou_reaproveitamento",
  "metrics_mean_top_matches": {
    "word_ngram_jaccard": 0.12,
    "winnowing_fingerprint_jaccard": 0.18,
    "tfidf_cosine": 0.46,
    "jensen_shannon_similarity": 0.72
  },
  "aligned_passages": [],
  "internal_style_alerts": []
}
```

## Próximos passos para produção

1. Criar corpus de pares rotulados por especialistas, incluindo citações legítimas, textos comuns, paráfrases e plágio direto em português.
2. Separar treino/validação/teste por documento e autor; prevenir vazamento de fonte.
3. Treinar classificador calibrado (regressão logística ou gradient boosting calibrado) e avaliar PR-AUC, recall por classe, Brier score e calibração por área.
4. Adicionar POS-tagging em português, segmentação robusta e alinhamento textual detalhado.
5. Definir retenção, criptografia, controle de acesso, exclusão e consentimento antes de hospedar documentos de terceiros.
6. Fazer revisão humana de todos os alertas; não usar o resultado isoladamente para sanções.

## Licença

MIT. Consulte `LICENSE`.

