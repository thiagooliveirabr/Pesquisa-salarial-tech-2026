import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Pesquisa Salarial Tech Brasil 2026", page_icon="📊", layout="wide")


# ---------- Carregar os arquivos (uma vez só) ----------
@st.cache_resource
def carregar_modelo():
    return lgb.Booster(model_file="modelo_justo.txt")


@st.cache_data
def carregar_dados():
    with open("config_modelo.json", encoding="utf-8") as f:
        config = json.load(f)
    cargos = pd.read_csv("tabela_cargos_2026.csv")
    ufs = pd.read_csv("tabela_uf_2026.csv")
    curva = pd.read_csv("curva_carreira_2026.csv", index_col="faixa_idade")
    funil = pd.read_csv("funil_genero_2026.csv")
    return config, cargos, ufs, curva, funil


modelo = carregar_modelo()
config, tab_cargos, tab_uf, tab_curva, tab_funil = carregar_dados()


def reais(valor):
    return f"R$ {valor:,.0f}".replace(",", ".")


# ---------- Cabeçalho ----------
st.title("📊 Pesquisa Salarial Tech Brasil 2026")
st.write(
    "Quanto o mercado de tecnologia paga, e se paga de forma justa. "
    "Baseado em cerca de 190 mil contratações CLT reais (Novo CAGED, jan–out/2026)."
)

aba1, aba2, aba3 = st.tabs(["💰 Quanto paga?", "🧮 Calculadora", "⚖️ O mercado é justo?"])


# ---------- Aba 1: Quanto paga? ----------
with aba1:
    st.subheader("Salário de contratação por cargo")
    cargo_escolhido = st.selectbox("Escolha o cargo", sorted(tab_cargos["Descrição"]))
    linha = tab_cargos[tab_cargos["Descrição"] == cargo_escolhido].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("P25 (25% ganham até)", reais(linha["P25"]))
    c2.metric("Mediana", reais(linha["mediana"]))
    c3.metric("P75 (75% ganham até)", reais(linha["P75"]))
    st.caption(f"Baseado em {int(linha['n']):,} contratações em 2026.".replace(",", "."))

    st.subheader("Ranking de cargos (mediana)")
    ranking = tab_cargos.sort_values("mediana")[["Descrição", "mediana"]].set_index("Descrição")
    st.bar_chart(ranking, horizontal=True, height=700)


# ---------- Aba 2: Calculadora ----------
with aba2:
    st.subheader("Quanto o mercado paga para o seu perfil?")
    st.caption("O modelo foi treinado sem a variável sexo, para não reproduzir o gap de gênero do mercado.")

    cargos = {v: int(k) for k, v in config["cargos"].items()}
    ufs = {v: int(k) for k, v in config["ufs"].items() if v != "Não identificado"}
    escolaridades_usadas = [5, 6, 7, 8, 9, 80, 10, 11]
    escolaridades = {config["escolaridades"][str(c)]: c for c in escolaridades_usadas}

    col_a, col_b = st.columns(2)
    cargo_nome = col_a.selectbox("Cargo", sorted(cargos))
    uf_nome = col_b.selectbox("Estado", sorted(ufs), index=sorted(ufs).index("São Paulo"))
    esc_nome = col_a.selectbox("Escolaridade", list(escolaridades), index=4)
    idade = col_b.slider("Idade", 18, 65, 28)
    oferta = st.number_input("Oferta salarial (opcional, em R$)", min_value=0, step=100, value=0)

    perfil = pd.DataFrame([{
        "cbo2002ocupação": cargos[cargo_nome],
        "uf": ufs[uf_nome],
        "graudeinstrução": escolaridades[esc_nome],
        "idade": idade,
        "horascontratuais": 44,
    }])
    for col in ["cbo2002ocupação", "uf", "graudeinstrução"]:
        perfil[col] = pd.Categorical(perfil[col], categories=config["categorias"][col])
    perfil = perfil[config["colunas"]]

    central = float(np.exp(modelo.predict(perfil)[0]))
    baixo = central * np.exp(config["q_baixo"])
    alto = central * np.exp(config["q_alto"])

    m1, m2 = st.columns(2)
    m1.metric("Salário de mercado estimado", reais(central))
    m2.metric("Faixa típica", f"{reais(baixo)} a {reais(alto)}")

    if oferta > 0:
        cr = oferta / central
        if cr < 0.9:
            st.error(f"Compa-ratio {cr:.2f}: a oferta está {abs(1 - cr):.0%} abaixo do mercado.")
        elif cr <= 1.1:
            st.success(f"Compa-ratio {cr:.2f}: a oferta está alinhada ao mercado.")
        else:
            st.info(f"Compa-ratio {cr:.2f}: a oferta está {cr - 1:.0%} acima do mercado.")

    st.caption(
        "Estimativa de referência, não um valor exato: o modelo explica cerca de 65% das "
        "diferenças salariais. Experiência, empresa e negociação também pesam."
    )


# ---------- Aba 3: O mercado é justo? ----------
with aba3:
    st.subheader("Gap de gênero nas contratações de tech")
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Mulheres nas contratações", "21%")
    g2.metric("Gap salarial médio", "10,8%")
    g3.metric("Não explicado pelo perfil", "87%")
    g4.metric("Custo anual para corrigir", "R$ 308 mi")
    st.write(
        "Só 13% da diferença se explica por cargo, escolaridade, idade ou estado. "
        "Corrigir a parte não explicada custaria cerca de 1,9% da folha de contratação de tech."
    )

    st.subheader("Onde as mulheres são contratadas (% por cargo)")
    funil = tab_funil.sort_values("pct_mulheres")[["Descrição", "pct_mulheres"]].set_index("Descrição")
    st.bar_chart(funil, horizontal=True, height=700)

    st.subheader("O CEP ainda define o salário")
    st.write("Quanto cada estado paga a mais ou a menos que São Paulo, para o mesmo cargo e perfil (%).")
    geo = tab_uf.sort_values("efeito_mesmo_perfil_%")[["uf", "efeito_mesmo_perfil_%"]].set_index("uf")
    st.bar_chart(geo, horizontal=True, height=650)

    st.subheader("O cargo define o teto da carreira")
    st.line_chart(tab_curva)


# ---------- Rodapé ----------
st.divider()
st.caption(
    "Fonte: microdados do Novo CAGED (MTE), jan–out/2026. Apenas contratações CLT em cargos de "
    "tecnologia (CBO 212, 317 e 1425). Não inclui PJ, bônus nem benefícios. "
    "Projeto de Thiago Oliveira."
)
