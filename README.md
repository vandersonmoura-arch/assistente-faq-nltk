# Assistente de FAQ com NLTK (Barbearia Corte Fino)

Protótipo do assistente descrito na A3 de Introdução à IA. Roda no terminal, sem custo de API.

## Como rodar

```bash
pip install nltk scikit-learn
python assistente.py --teste   # 14 perguntas de teste com a confiança de cada uma
python assistente.py           # conversa com o Léo no terminal
python assistente.py --debug   # conversa mostrando os logs detalhados
```

Na primeira execução, o script baixa sozinho dois recursos do NLTK: `stopwords` e `rslp`.

## Arquivos

| Arquivo | O que é |
| --- | --- |
| `assistente.py` | Pipeline de PLN, classificador e loop de conversa |
| `base_faq.csv` | Base de conhecimento: uma linha por intenção, exemplos separados por `\|`, separador `;` (abre no Excel) |
| `perguntas_sem_resposta.csv` | Criado automaticamente: toda pergunta abaixo do limiar, para a revisão semanal |

## Como o pipeline corresponde à A3

| Etapa da A3 | No código |
| --- | --- |
| Normalização | `lower()` e dicionário `ABREVIACOES` ("vcs" → "vocês") |
| Tokenização | `RegexpTokenizer(r"\w+")` do NLTK |
| Remoção de stopwords | `stopwords.words("portuguese")` do NLTK, mantendo "não", "onde", "qual" etc. |
| Lematização | `RSLPStemmer` do NLTK (radicalização: o NLTK não tem lematizador para português) |
| Classificação por TF-IDF + cosseno | `TfidfVectorizer` + `cosine_similarity` do scikit-learn |
| Extração de entidades | `extrair_entidades()`: regras para dia, horário, serviço e barbeiro |
| Limiar e fallback | `LIMIAR_CONFIANCA = 0.45`; abaixo disso registra a pergunta e, na 2ª falha seguida, transfere para humano |

## Como melhorar as respostas

1. Rode o assistente e veja `perguntas_sem_resposta.csv`.
2. Para cada pergunta legítima, acrescente-a como exemplo na intenção certa em `base_faq.csv`, ou crie uma intenção nova.
3. Rode `--teste` de novo. Se perguntas fora do assunto passarem do limiar, suba o valor; se perguntas válidas caírem no fallback, acrescente exemplos (prefira isso a baixar o limiar).
