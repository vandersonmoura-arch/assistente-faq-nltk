"""
Assistente de FAQ com NLTK + TF-IDF (protótipo da A3 de Introdução à IA).

Pipeline de PLN aplicado a cada mensagem:
  1. Normalização      -> minúsculas, abreviações expandidas ("vcs" -> "vocês")
  2. Tokenização       -> RegexpTokenizer do NLTK
  3. Stopwords         -> lista em português do NLTK (mantendo palavras úteis como "não" e "onde")
  4. Remoção de acentos -> "sábado" e "sabado" viram a mesma palavra (o cliente nem sempre acentua)
  5. Radicalização     -> RSLPStemmer do NLTK ("abrem", "abre" -> "abr")
  6. Classificação     -> TF-IDF (scikit-learn) + similaridade do cosseno contra os exemplos da base
  7. Entidades         -> regras simples para dia, horário, serviço e barbeiro

Se a confiança for menor que o limiar, o assistente não chuta: usa o fallback,
registra a pergunta em perguntas_sem_resposta.csv e, na 2ª falha seguida, transfere para humano.

Uso:
  python assistente.py            # conversa no terminal
  python assistente.py --teste    # roda as perguntas de teste e mostra a confiança
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------- configuração
PASTA = Path(__file__).resolve().parent
ARQUIVO_BASE = PASTA / "base_faq.csv"
ARQUIVO_SEM_RESPOSTA = PASTA / "perguntas_sem_resposta.csv"
LIMIAR_CONFIANCA = 0.45          # ajuste com --teste (ver README)
FALHAS_PARA_TRANSFERIR = 2

RESPOSTA_FALLBACK = (
    "Boa pergunta! Essa eu não sei responder com certeza. "
    "Vou passar para um dos nossos barbeiros, que te responde em até 30 minutos "
    "no horário de funcionamento."
)
RESPOSTA_TRANSFERENCIA = (
    "Não consegui te entender, e não quero te fazer perder tempo. "
    "Já chamei alguém da equipe para continuar com você."
)

ABREVIACOES = {
    "vc": "você", "vcs": "vocês", "q": "que", "pq": "porque", "tb": "também",
    "tbm": "também", "hj": "hoje", "amanha": "amanhã", "sab": "sábado",
    "pra": "para", "pro": "para", "ta": "está", "tá": "está", "td": "tudo",
    "blz": "beleza", "obg": "obrigado", "msg": "mensagem", "qto": "quanto",
}
# Palavras da lista de stopwords que mudam o sentido da pergunta: não remover.
MANTER = {"não", "onde", "quando", "como", "qual", "até", "tem"}

# Opções do menu da saudação. Números isolados são descartados pelo PLN,
# então o menu é tratado antes da classificação.
OPCOES_MENU = {
    "1": ["agendar"],
    "2": ["consultar_preco"],
    "3": ["consultar_endereco", "consultar_horario"],
    "4": ["falar_atendente"],
}
PADRAO_MENU = re.compile(r"^\s*(?:op[cç][aã]o\s*)?([1-4])\s*[.)!]?\s*$", re.IGNORECASE)

DIAS = r"(segunda|terça|terca|quarta|quinta|sexta|sábado|sabado|domingo|hoje|amanhã|amanha)"
SERVICOS = r"(degradê|degrade|barba|corte|sobrancelha|pigmentação|pigmentacao|hidratação|hidratacao|pezinho|desenho)"
BARBEIROS = r"(marcos|rafael|diego)"

log = logging.getLogger("assistente")


# ---------------------------------------------------------------- recursos NLTK
def garantir_recursos_nltk() -> None:
    """Baixa stopwords e o stemmer RSLP na primeira execução."""
    for recurso, caminho in (("stopwords", "corpora/stopwords"), ("rslp", "stemmers/rslp")):
        try:
            nltk.data.find(caminho)
        except LookupError:
            log.info("Baixando recurso do NLTK: %s", recurso)
            if not nltk.download(recurso, quiet=True):
                sys.exit(f"Não foi possível baixar '{recurso}' do NLTK. Verifique a internet.")


# ---------------------------------------------------------------- PLN
class PreProcessador:
    def __init__(self) -> None:
        self.tokenizer = RegexpTokenizer(r"\w+")
        self.stemmer = RSLPStemmer()
        # a lista também fica sem acentos, porque o cliente nem sempre acentua
        self.stopwords = {self.remover_acentos(w) for w in set(stopwords.words("portuguese")) - MANTER}

    @staticmethod
    def remover_acentos(texto: str) -> str:
        nfkd = unicodedata.normalize("NFKD", texto)
        return "".join(c for c in nfkd if not unicodedata.combining(c))

    def tokens(self, texto: str) -> list[str]:
        texto = texto.lower()
        tokens = self.tokenizer.tokenize(texto)
        tokens = [self.remover_acentos(ABREVIACOES.get(t, t)) for t in tokens]
        tokens = [t for t in tokens if t not in self.stopwords and not t.isdigit()]
        tokens = [self.stemmer.stem(t) for t in tokens]
        return tokens

    def processar(self, texto: str) -> str:
        return " ".join(self.tokens(texto))


def extrair_entidades(texto: str) -> dict[str, str]:
    t = texto.lower()
    entidades: dict[str, str] = {}
    if m := re.search(DIAS, t):
        entidades["dia"] = m.group(1)
    if m := re.search(r"\b(\d{1,2})\s*(?:h|:|horas?)\s*(\d{2})?\b", t):
        entidades["horario"] = f"{int(m.group(1)):02d}:{m.group(2) or '00'}"
    if m := re.search(SERVICOS, t):
        entidades["servico"] = m.group(1)
    if m := re.search(BARBEIROS, t):
        entidades["barbeiro"] = m.group(1).capitalize()
    return entidades


# ---------------------------------------------------------------- base e classificador
@dataclass
class Intencao:
    nome: str
    exemplos: list[str]
    resposta: str


def carregar_base(arquivo: Path) -> list[Intencao]:
    if not arquivo.exists():
        sys.exit(f"Base não encontrada: {arquivo}")
    intencoes: list[Intencao] = []
    with arquivo.open(encoding="utf-8-sig", newline="") as f:
        for n, linha in enumerate(csv.DictReader(f, delimiter=";"), start=2):
            try:
                exemplos = [e.strip() for e in linha["exemplos"].split("|") if e.strip()]
                if not exemplos or not linha["resposta"].strip():
                    raise ValueError("exemplos ou resposta vazios")
                intencoes.append(Intencao(linha["intencao"].strip(), exemplos, linha["resposta"].strip()))
            except (KeyError, AttributeError, ValueError) as erro:
                log.warning("Linha %d da base ignorada (%s)", n, erro)
    if not intencoes:
        sys.exit("A base não tem nenhuma intenção válida.")
    log.info("Base carregada: %d intenções, %d exemplos",
             len(intencoes), sum(len(i.exemplos) for i in intencoes))
    return intencoes


class Classificador:
    def __init__(self, intencoes: list[Intencao], pre: PreProcessador) -> None:
        self.pre = pre
        self.intencoes = intencoes
        self.rotulos: list[int] = []
        textos: list[str] = []
        for idx, intencao in enumerate(intencoes):
            for exemplo in intencao.exemplos:
                textos.append(pre.processar(exemplo))
                self.rotulos.append(idx)
        # palavras (1 e 2 em sequência) + pedaços de 3 a 5 letras: tolera erros de digitação
        self.vet_palavras = TfidfVectorizer(ngram_range=(1, 2))
        self.vet_letras = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.m_palavras = self.vet_palavras.fit_transform(textos)
        self.m_letras = self.vet_letras.fit_transform(textos)

    def por_nome(self, nome: str) -> Intencao | None:
        return next((i for i in self.intencoes if i.nome == nome), None)

    def classificar(self, mensagem: str) -> tuple[Intencao, float]:
        texto = self.pre.processar(mensagem)
        if not texto:
            return self.intencoes[0], 0.0
        sim_p = cosine_similarity(self.vet_palavras.transform([texto]), self.m_palavras)[0]
        sim_l = cosine_similarity(self.vet_letras.transform([texto]), self.m_letras)[0]
        sim = 0.5 * sim_p + 0.5 * sim_l
        melhor = int(sim.argmax())
        return self.intencoes[self.rotulos[melhor]], float(sim[melhor])


# ---------------------------------------------------------------- conversa
@dataclass
class Assistente:
    classificador: Classificador
    limiar: float = LIMIAR_CONFIANCA
    falhas_seguidas: int = field(default=0)

    def registrar_sem_resposta(self, mensagem: str, palpite: str, confianca: float) -> None:
        novo = not ARQUIVO_SEM_RESPOSTA.exists()
        try:
            with ARQUIVO_SEM_RESPOSTA.open("a", encoding="utf-8", newline="") as f:
                w = csv.writer(f, delimiter=";")
                if novo:
                    w.writerow(["data_hora", "mensagem", "intencao_mais_proxima", "confianca"])
                w.writerow([datetime.now().isoformat(timespec="seconds"), mensagem, palpite, f"{confianca:.2f}"])
        except OSError as erro:
            log.error("Falha ao registrar pergunta sem resposta: %s", erro)

    def responder_menu(self, opcao: str) -> dict | None:
        intencoes = [self.classificador.por_nome(n) for n in OPCOES_MENU[opcao]]
        intencoes = [i for i in intencoes if i is not None]
        if not intencoes:
            log.error("Opção %s do menu aponta para intenção que não existe na base", opcao)
            return None
        self.falhas_seguidas = 0
        return {"resposta": "\n".join(i.resposta for i in intencoes),
                "intencao": "+".join(i.nome for i in intencoes), "confianca": 1.0,
                "acao": f"menu {opcao}", "entidades": {}}

    def responder(self, mensagem: str) -> dict:
        if (m := PADRAO_MENU.match(mensagem)) and (r := self.responder_menu(m.group(1))):
            return r
        intencao, confianca = self.classificador.classificar(mensagem)
        entidades = extrair_entidades(mensagem)
        if confianca >= self.limiar:
            self.falhas_seguidas = 0
            resposta, acao = intencao.resposta, "respondeu"
        else:
            self.falhas_seguidas += 1
            self.registrar_sem_resposta(mensagem, intencao.nome, confianca)
            if self.falhas_seguidas >= FALHAS_PARA_TRANSFERIR:
                resposta, acao = RESPOSTA_TRANSFERENCIA, "transferiu"
                self.falhas_seguidas = 0
            else:
                resposta, acao = RESPOSTA_FALLBACK, "fallback"
        log.debug("msg=%r intencao=%s conf=%.2f acao=%s", mensagem, intencao.nome, confianca, acao)
        return {"resposta": resposta, "intencao": intencao.nome, "confianca": round(confianca, 2),
                "acao": acao, "entidades": entidades}


PERGUNTAS_TESTE = [
    "2", "opção 3", "vcs abrem domingo???", "q horas fecha no sabado", "onde fica a barbearia?",
    "quanto ta o degrade", "aceita pix?", "quero marcar corte e barba sabado as 10h com o rafael",
    "vou chegar atrasado uns 5 min", "meu filho tem 4 anos", "tem onde parar o carro?",
    "quero falar com alguém", "vocês fazem platinado?", "qual o melhor time do brasil?",
]


def construir() -> Assistente:
    garantir_recursos_nltk()
    pre = PreProcessador()
    return Assistente(Classificador(carregar_base(ARQUIVO_BASE), pre))


def main() -> None:
    parser = argparse.ArgumentParser(description="Assistente de FAQ com NLTK")
    parser.add_argument("--teste", action="store_true", help="roda as perguntas de teste")
    parser.add_argument("--debug", action="store_true", help="mostra os logs detalhados")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    assistente = construir()
    if args.teste:
        print(f"\nLimiar de confiança: {assistente.limiar}\n")
        for pergunta in PERGUNTAS_TESTE:
            r = assistente.responder(pergunta)
            print(f"{r['confianca']:.2f}  {r['acao']:<10} {r['intencao']:<26} {pergunta}"
                  + (f"   entidades={r['entidades']}" if r["entidades"] else ""))
        return

    print("Léo, da Corte Fino. Digite 'sair' para encerrar.\n")
    while True:
        try:
            mensagem = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if mensagem.lower() in {"sair", "exit"}:
            break
        if not mensagem:
            continue
        r = assistente.responder(mensagem)
        print(f"Léo: {r['resposta']}")
        print(f"     [{r['intencao']} | confiança {r['confianca']} | {r['acao']} | {r['entidades']}]\n")


if __name__ == "__main__":
    main()
