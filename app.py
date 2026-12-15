import json

import altair as alt
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Pesquisa Salarial Tech Brasil 2026", page_icon="📊", layout="wide")

MINIMO = 30  # mínimo de contratações para mostrar um número

# Nomes usados no mercado para cada código oficial (aproximação)
NOMES_MERCADO = {
    212405: "Dev / desenvolvedor(a) de software",
    317210: "Help desk / suporte N1",
    212420: "Suporte N2-N3 / infraestrutura",
    317110: "Programador(a)",
    212410: "Redes e telecom",
    317205: "Operador(a) de sistemas / NOC",
    142520: "Gerente de projetos / PMO",
    212320: "Segurança da informação / cyber",
    212430: "QA / testes",
    212415: "Automação / RPA",
    212205: "Engenheiro(a) de software ou de dados",
    212215: "DevOps / SRE / cloud",
    212305: "DBA / banco de dados",
    142510: "Gerente de engenharia / head de tecnologia",
    212425: "Arquiteto(a) de soluções / software",
    212315: "Sysadmin",
    142530: "Gerente de service desk / suporte",
    317105: "Desenvolvedor(a) web",
    212310: "Administrador(a) de redes",
    317115: "Programador(a) CNC (industrial)",
    142505: "Gerente de infraestrutura / redes",
    142535: "Coordenação / gestão de TI",
    142515: "Gerente de operações de TI",
    317120: "Desenvolvedor(a) multimídia",
    142525: "Gerente de segurança / CISO",
    212210: "Engenheiro(a) de hardware",
}


# ---------- Carregar dados e modelo ----------
@st.cache_resource
def carregar_modelo():
    return lgb.Booster(model_file="modelo_justo.txt")


@st.cache_data
def carregar_dados():
    with open("config_modelo.json", encoding="utf-8") as f:
        config = json.load(f)
    base = pd.read_csv("base_site.csv.gz")
    base["uf"] = base["uf"].replace({"Minas gerais": "Minas Gerais"})
    nomes = {int(k): v for k, v in config["cargos"].items()}
    base["cargo_nome"] = base["cargo"].map(
        lambda c: f"{nomes.get(c, c)} ({NOMES_MERCADO.get(c, '')})")
    base["faixa_idade"] = pd.cut(base["idade"], bins=[0, 24, 29, 34, 39, 49, 100],
                                 labels=["até 24", "25-29", "30-34", "35-39", "40-49", "50+"])
    ufs = pd.read_csv("tabela_uf_2026.csv")
    ufs["uf"] = ufs["uf"].replace({"Minas gerais": "Minas Gerais"})
    funil = pd.read_csv("funil_genero_2026.csv")
    return config, base, ufs, funil


modelo = carregar_modelo()
config, base, tab_uf, tab_funil = carregar_dados()


def reais(valor):
    return f"R$ {valor:,.0f}".replace(",", ".")


def mil(valor):
    return f"R$ {valor / 1000:.1f} mil".replace(".", ",")


def numero(valor):
    return f"{valor:,.0f}".replace(",", ".")


def resumo(dados):
    s = dados["salario"]
    return {
        "n": len(s),
        "P10": s.quantile(0.10), "P25": s.quantile(0.25), "P50": s.median(),
        "P75": s.quantile(0.75), "P90": s.quantile(0.90),
    }


def barras(df, campo_nome, campo_valor, titulo_valor, formato=",.0f", altura=None, cor="#257de0"):
    altura = altura or max(200, 28 * len(df))
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4, color=cor)
        .encode(
            x=alt.X(f"{campo_valor}:Q", title=titulo_valor),
            y=alt.Y(f"{campo_nome}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=420)),
            tooltip=[alt.Tooltip(f"{campo_nome}:N"), alt.Tooltip(f"{campo_valor}:Q", format=formato)],
        )
        .properties(height=altura)
    )


# ---------- Cabeçalho ----------
st.title("📊 Pesquisa Salarial Tech Brasil 2026")
st.write(
    f"Quanto o mercado de tecnologia paga, e se paga de forma justa. "
    f"Baseado em **{numero(len(base))} contratações CLT reais** do Novo CAGED (jan–out/2026)."
)

# ---------- Filtros (barra lateral) ----------
st.sidebar.header("Filtros")
TODOS = "Todos"
op_cargo = [TODOS] + sorted(base["cargo_nome"].unique())
op_uf = [TODOS] + sorted(base["uf"].unique())
op_setor = [TODOS] + sorted(base["setor"].unique())
op_esc = [TODOS] + ["Médio Completo", "Superior Incompleto", "Superior Completo",
                    "Pós-Graduação completa", "Mestrado", "Doutorado"]
op_idade = [TODOS] + ["até 24", "25-29", "30-34", "35-39", "40-49", "50+"]

f_cargo = st.sidebar.selectbox("Cargo", op_cargo)
f_uf = st.sidebar.selectbox("Estado", op_uf)
f_setor = st.sidebar.selectbox("Setor da empresa", op_setor)
f_esc = st.sidebar.selectbox("Escolaridade", op_esc)
f_idade = st.sidebar.selectbox("Faixa de idade", op_idade)
st.sidebar.caption(f"Números só aparecem quando há pelo menos {MINIMO} contratações no recorte.")

filtro = base
if f_cargo != TODOS:
    filtro = filtro[filtro["cargo_nome"] == f_cargo]
if f_uf != TODOS:
    filtro = filtro[filtro["uf"] == f_uf]
if f_setor != TODOS:
    filtro = filtro[filtro["setor"] == f_setor]
if f_esc != TODOS:
    filtro = filtro[filtro["escolaridade"] == f_esc]
if f_idade != TODOS:
    filtro = filtro[filtro["faixa_idade"] == f_idade]

aba_painel, aba_calc, aba_rel, aba_met = st.tabs(
    ["📊 Painel", "🧮 Calculadora", "📑 Relatório", "ℹ️ Metodologia"])


# ======================================================================
# ABA 1 - PAINEL
# ======================================================================
with aba_painel:
    if len(filtro) < MINIMO:
        st.warning(
            f"Esse recorte tem só {len(filtro)} contratações, menos que o mínimo de {MINIMO}. "
            "Abra algum filtro para ver números confiáveis.")
    else:
        r = resumo(filtro)
        mulheres = (filtro["sexo"] == "Mulher").mean() * 100

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Contratações no recorte", numero(r["n"]))
        k2.metric("Salário mediano", reais(r["P50"]))
        k3.metric("Faixa típica (mil R$)", f"{r['P25']/1000:.1f} a {r['P75']/1000:.1f}".replace(".", ","))
        k4.metric("Mulheres nas contratações", f"{mulheres:.0f}%")

        st.subheader("Salário por nível (estimado)")
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Júnior", reais(r["P25"]))
        n2.metric("Pleno", reais(r["P50"]))
        n3.metric("Sênior", reais(r["P75"]))
        n4.metric("Especialista", reais(r["P90"]))
        st.caption(
            "O CAGED não informa a senioridade. Os níveis são estimados pela posição na faixa "
            "salarial do recorte: júnior = P25, pleno = mediana, sênior = P75, especialista = P90. "
            "É o mesmo raciocínio dos portais de salário que usam dados do CAGED.")

        st.subheader("Como os salários se distribuem")
        limite = filtro["salario"].quantile(0.98)
        hist = (
            alt.Chart(filtro[filtro["salario"] <= limite])
            .mark_bar(color="#257de0")
            .encode(
                x=alt.X("salario:Q", bin=alt.Bin(maxbins=40), title="Salário de contratação (R$)"),
                y=alt.Y("count():Q", title="Contratações"),
            )
            .properties(height=260)
        )
        st.altair_chart(hist)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Cidades: quem paga mais")
            cid = (filtro.groupby("cidade")["salario"].agg(n="count", mediana="median")
                   .query(f"n >= {MINIMO}").sort_values("mediana", ascending=False).head(12)
                   .reset_index())
            if len(cid):
                st.altair_chart(barras(cid, "cidade", "mediana", "Salário mediano (R$)"))
            else:
                st.info("Nenhuma cidade com contratações suficientes nesse recorte.")
        with col_b:
            st.subheader("Setores: quem paga mais")
            setr = (filtro.groupby("setor")["salario"].agg(n="count", mediana="median")
                    .query(f"n >= {MINIMO}").sort_values("mediana", ascending=False).reset_index())
            if len(setr):
                st.altair_chart(barras(setr, "setor", "mediana", "Salário mediano (R$)", cor="#00b894"))
            else:
                st.info("Nenhum setor com contratações suficientes nesse recorte.")

        if f_cargo == TODOS:
            st.subheader("Cargos: quanto cada um paga")
            carg = (filtro.groupby("cargo_nome")["salario"].agg(n="count", mediana="median")
                    .query(f"n >= {MINIMO}").sort_values("mediana", ascending=False).reset_index())
            st.altair_chart(barras(carg, "cargo_nome", "mediana", "Salário mediano (R$)"))

        st.subheader("Evolução mês a mês")
        mensal = filtro.groupby("mes")["salario"].agg(n="count", mediana="median").reset_index()
        meses = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
        mensal["mês"] = mensal["mes"].map(lambda m: f"{meses[m % 100 - 1]}/{str(m // 100)[2:]}")
        linha = (
            alt.Chart(mensal)
            .mark_line(point=True, color="#257de0")
            .encode(x=alt.X("mês:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("mediana:Q", title="Salário mediano (R$)", scale=alt.Scale(zero=False)),
                    tooltip=["mês", alt.Tooltip("mediana:Q", format=",.0f"),
                             alt.Tooltip("n:Q", title="contratações")])
            .properties(height=260)
        )
        st.altair_chart(linha)

        st.subheader("Tabela completa por cargo e estado")
        tabela = (
            filtro.groupby(["cargo_nome", "uf"])["salario"]
            .agg(contratacoes="count",
                 junior=lambda s: s.quantile(0.25),
                 pleno="median",
                 senior=lambda s: s.quantile(0.75),
                 especialista=lambda s: s.quantile(0.90))
            .query(f"contratacoes >= {MINIMO}")
            .round(0)
            .reset_index()
            .rename(columns={"cargo_nome": "cargo", "uf": "estado"})
            .sort_values(["cargo", "pleno"], ascending=[True, False])
        )
        st.dataframe(tabela, hide_index=True, height=400)
        st.download_button(
            "Baixar tabela (CSV)", tabela.to_csv(index=False).encode("utf-8-sig"),
            file_name="pesquisa_salarial_tech_2026.csv", mime="text/csv")


# ======================================================================
# ABA 2 - CALCULADORA
# ======================================================================
with aba_calc:
    st.subheader("Quanto o mercado paga para o seu perfil?")
    st.caption("O modelo de machine learning foi treinado sem a variável sexo, "
               "para não reproduzir o gap de gênero do mercado.")

    cargos = {f"{v} ({NOMES_MERCADO.get(int(k), '')})": int(k) for k, v in config["cargos"].items()}
    ufs = {v.replace("Minas gerais", "Minas Gerais"): int(k)
           for k, v in config["ufs"].items() if v != "Não identificado"}
    esc_usadas = [5, 6, 7, 8, 9, 80, 10, 11]
    escolaridades = {config["escolaridades"][str(c)]: c for c in esc_usadas}

    c1, c2 = st.columns(2)
    lista_cargos = sorted(cargos)
    cargo_nome = c1.selectbox("Cargo", lista_cargos, key="calc_cargo")
    lista_ufs = sorted(ufs)
    uf_nome = c2.selectbox("Estado", lista_ufs, index=lista_ufs.index("São Paulo"), key="calc_uf")
    esc_nome = c1.selectbox("Escolaridade", list(escolaridades), index=4, key="calc_esc")
    idade = c2.slider("Idade", 18, 65, 28)
    oferta = st.number_input("Oferta salarial (opcional, em R$)", min_value=0, step=100, value=0)

    perfil = pd.DataFrame([{
        "cbo2002ocupação": cargos[cargo_nome], "uf": ufs[uf_nome],
        "graudeinstrução": escolaridades[esc_nome], "idade": idade, "horascontratuais": 44,
    }])
    for col in ["cbo2002ocupação", "uf", "graudeinstrução"]:
        perfil[col] = pd.Categorical(perfil[col], categories=config["categorias"][col])
    perfil = perfil[config["colunas"]]

    central = float(np.exp(modelo.predict(perfil)[0]))
    baixo = central * np.exp(config["q_baixo"])
    alto = central * np.exp(config["q_alto"])

    m1, m2 = st.columns(2)
    m1.metric("Salário de mercado estimado", reais(central))
    m2.metric("Faixa típica", f"{mil(baixo)} a {mil(alto)}")

    if oferta > 0:
        cr = oferta / central
        if cr < 0.9:
            st.error(f"Compa-ratio {cr:.2f}: a oferta está {1 - cr:.0%} abaixo do mercado. "
                     "Risco alto de recusa ou de saída precoce.")
        elif cr <= 1.1:
            st.success(f"Compa-ratio {cr:.2f}: a oferta está alinhada ao mercado.")
        else:
            st.info(f"Compa-ratio {cr:.2f}: a oferta está {cr - 1:.0%} acima do mercado, competitiva.")

    ref = base[(base["cargo"] == cargos[cargo_nome]) & (base["uf"] == uf_nome)]
    if len(ref) >= MINIMO:
        r = resumo(ref)
        st.write(f"**Para comparar:** contratações reais desse cargo em {uf_nome} "
                 f"({numero(r['n'])} em 2026):")
        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Júnior (est.)", reais(r["P25"]))
        x2.metric("Pleno (est.)", reais(r["P50"]))
        x3.metric("Sênior (est.)", reais(r["P75"]))
        x4.metric("Especialista (est.)", reais(r["P90"]))

    st.caption("Estimativa de referência, não um valor exato: o modelo explica cerca de 65% das "
               "diferenças salariais. Experiência real, empresa e negociação também pesam.")


# ======================================================================
# ABA 3 - RELATÓRIO
# ======================================================================
with aba_rel:
    st.header("Principais achados")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Contratações analisadas", numero(len(base)))
    a2.metric("Mediana tech vs. Brasil", "≈ 2x")
    a3.metric("Gap de gênero", "10,8%")
    a4.metric("Custo anual para corrigir", "R$ 308 mi")

    # --- Mapa do mercado
    st.subheader("1. Mapa do mercado: demanda × salário")
    mapa = (base.groupby(["cargo", "cargo_nome"])["salario"].agg(n="count", mediana="median")
            .query("n >= 200").reset_index())
    mapa["apelido"] = mapa["cargo"].map(NOMES_MERCADO)
    corte_n, corte_s = mapa["n"].median(), mapa["mediana"].median()
    pontos = alt.Chart(mapa).mark_circle(size=120, color="#257de0").encode(
        x=alt.X("n:Q", scale=alt.Scale(type="log"), title="Contratações em 2026 (escala log)"),
        y=alt.Y("mediana:Q", title="Salário mediano (R$)"),
        tooltip=["cargo_nome", alt.Tooltip("n:Q", format=",.0f"), alt.Tooltip("mediana:Q", format=",.0f")])
    rotulos = alt.Chart(mapa).mark_text(align="left", dx=8, fontSize=11).encode(
        x="n:Q", y="mediana:Q", text="apelido")
    linhas = (alt.Chart(pd.DataFrame({"x": [corte_n]})).mark_rule(strokeDash=[6, 4], color="gray").encode(x="x:Q")
              + alt.Chart(pd.DataFrame({"y": [corte_s]})).mark_rule(strokeDash=[6, 4], color="gray").encode(y="y:Q"))
    st.altair_chart((pontos + rotulos + linhas).properties(height=520))
    st.markdown(
        "O **dev / desenvolvedor de software** é o centro do mercado: cerca de 30% das contratações, "
        "com mediana perto de R\\$ 7,4 mil. **Segurança da informação** se destaca: o analista está no "
        "quadrante quente e o gerente de segurança é o cargo mais bem pago. A base da pirâmide "
        "(help desk, suporte e operação) soma cerca de 35% das contratações, com medianas entre "
        "R\\$ 2 mil e R\\$ 3 mil. **O nome do cargo pesa:** programador e analista de desenvolvimento "
        "fazem trabalhos próximos, mas têm uma diferença de cerca de 76% na mediana.")

    # --- Dispersão
    st.subheader("2. Onde está o espaço para negociar")
    disp = (base.groupby("cargo")["salario"]
            .agg(n="count", P25=lambda s: s.quantile(0.25), P75=lambda s: s.quantile(0.75))
            .query("n >= 200").reset_index())
    disp["dispersao"] = (disp["P75"] / disp["P25"]).round(2)
    disp["cargo"] = disp["cargo"].map(NOMES_MERCADO)
    st.altair_chart(barras(disp, "cargo", "dispersao", "P75 ÷ P25 (quanto maior, mais heterogêneo)",
                           formato=".2f", cor="#f47230"))
    st.markdown(
        "Em cargos de dispersão alta, o mesmo título pode pagar o triplo: portfólio e negociação "
        "fazem muita diferença. Para o RH, dispersão alta sinaliza risco de iniquidade interna e pede "
        "níveis claros. Na base, pagar o topo da faixa custa pouco (help desk: cerca de R\\$ 470 acima "
        "da mediana) e pode reduzir o turnover.")

    # --- Escolaridade
    st.subheader("3. Vale a pena fazer a pós?")
    esc_tab = pd.DataFrame({
        "escolaridade": ["Médio completo", "Superior incompleto", "Superior completo",
                         "Pós-graduação", "Mestrado", "Doutorado"],
        "efeito": [-32.0, -23.7, 0.0, 20.6, 38.4, 40.1],
    })
    graf_esc = alt.Chart(esc_tab).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("efeito:Q", title="Diferença salarial vs. superior completo, mesmo cargo e perfil (%)"),
        y=alt.Y("escolaridade:N", sort=None, title=None, axis=alt.Axis(labelLimit=300)),
        color=alt.condition(alt.datum.efeito < 0, alt.value("#ec4647"), alt.value("#00b894")),
        tooltip=["escolaridade", "efeito"]).properties(height=240)
    st.altair_chart(graf_esc)
    st.markdown(
        "Concluir a graduação vale cerca de **+31%**. Uma pós de R\\$ 15 mil se paga em cerca de "
        "15 meses sobre um salário de R\\$ 5 mil. O doutorado quase não soma sobre o mestrado.")

    # --- Carreira
    st.subheader("4. O cargo define o teto da carreira")
    principais = base["cargo"].value_counts().head(4).index
    curva = (base[base["cargo"].isin(principais)]
             .groupby(["faixa_idade", "cargo"], observed=True)["salario"].median().reset_index())
    curva["cargo"] = curva["cargo"].map(NOMES_MERCADO)
    st.altair_chart(alt.Chart(curva).mark_line(point=True).encode(
        x=alt.X("faixa_idade:N", sort=None, title="Faixa de idade"),
        y=alt.Y("salario:Q", title="Salário mediano (R$)"),
        color=alt.Color("cargo:N", title=None, legend=alt.Legend(orient="bottom")),
        tooltip=["cargo", "faixa_idade", alt.Tooltip("salario:Q", format=",.0f")]).properties(height=360))
    st.markdown(
        "Em desenvolvimento, o salário de contratação cresce cerca de 2,5x ao longo da carreira. "
        "Em help desk, fica praticamente estável. O maior salto acontece cedo (+71% entre "
        "\"até 24\" e \"25-29\" em desenvolvimento), e a curva achata depois dos 40.")

    # --- Equidade
    st.subheader("5. Equidade de gênero")
    e1, e2, e3 = st.columns(3)
    e1.metric("Mulheres nas contratações", "21%")
    e2.metric("Gap explicado pelo perfil", "13%")
    e3.metric("Gap não explicado", "87%")
    st.markdown(
        "Mulheres entraram ganhando cerca de **11% menos**. Só 13% dessa diferença se explica por "
        "cargo, escolaridade, idade ou estado (decomposição de Oaxaca-Blinder). Corrigir a parte não "
        "explicada custaria cerca de **R\\$ 308 milhões por ano**, ou **1,9%** da folha de contratação.")

    gap_idade = (base[base["sexo"].isin(["Homem", "Mulher"])]
                 .groupby(["faixa_idade", "sexo"], observed=True)["salario"].median().unstack())
    gap_idade["gap"] = ((gap_idade["Mulher"] / gap_idade["Homem"] - 1) * 100).round(1)
    gap_idade = gap_idade.reset_index()
    st.write("**Gap de gênero por faixa de idade** (mediana das mulheres vs. homens, %)")
    st.altair_chart(alt.Chart(gap_idade).mark_bar(color="#ec4647", cornerRadiusEnd=4).encode(
        x=alt.X("faixa_idade:N", sort=None, title="Faixa de idade"),
        y=alt.Y("gap:Q", title="Diferença (%)"),
        tooltip=["faixa_idade", "gap"]).properties(height=260))

    st.write("**Onde as mulheres são contratadas** (% das contratações de cada cargo)")
    funil = tab_funil.copy()
    funil["cargo"] = funil["cbo2002ocupação"].map(NOMES_MERCADO)
    st.altair_chart(barras(funil, "cargo", "pct_mulheres", "% de mulheres", formato=".1f", cor="#ee7fac"))
    st.markdown(
        "A segregação é por **área**, não por nível: mais mulheres em gestão de projetos e QA, e quase "
        "nenhuma em infraestrutura, engenharia e arquitetura, trilhas que levam a salários de "
        "R\\$ 12 mil a R\\$ 14 mil.")

    # --- Geografia
    st.subheader("6. O CEP ainda define o salário")
    geo = tab_uf[["uf", "efeito_mesmo_perfil_%"]].rename(columns={"efeito_mesmo_perfil_%": "efeito"})
    st.altair_chart(alt.Chart(geo).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("efeito:Q", title="Diferença vs. São Paulo, mesmo cargo e perfil (%)"),
        y=alt.Y("uf:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)),
        color=alt.condition(alt.datum.efeito < -20, alt.value("#ec4647"), alt.value("#257de0")),
        tooltip=["uf", "efeito"]).properties(height=620))
    st.markdown(
        "Santa Catarina e Rio Grande do Sul pagam quase como SP para o mesmo perfil: a mediana "
        "bruta deles é menor por causa do tipo de vaga. No Nordeste, a diferença é real: de -23% "
        "(Ceará) a -36% (Paraíba). O trabalho remoto ainda não nivelou os salários.")

    # --- Viés
    st.subheader("7. O viés da inteligência artificial")
    st.markdown(
        "Um modelo treinado com esses dados estimava **11% a menos** para mulheres com perfil idêntico. "
        "A calculadora deste site foi treinada **sem a variável sexo**, e o custo em precisão foi de só "
        "R\\$ 18 por previsão (R² de 0,657 para 0,653). Equidade e precisão não são excludentes.")


# ======================================================================
# ABA 4 - METODOLOGIA
# ======================================================================
with aba_met:
    st.header("Metodologia")
    st.markdown("""
**Fonte:** microdados não identificados do Novo CAGED (Ministério do Trabalho e Emprego),
de janeiro a outubro de 2026.

**Recorte:** contratações CLT em cargos de tecnologia, nos grupos CBO 212 (profissionais de
informática), 317 (técnicos de informática) e 1425 (gerentes de TI). Esses grupos têm 26 códigos
de cargo no total. Os nomes de mercado mostrados entre parênteses são aproximações.

**Limpeza:** foram excluídos contratos intermitentes, de tempo parcial e de aprendiz, salários
zerados e os 1% mais baixos e mais altos, para remover erros de declaração.

**Níveis (júnior, pleno, sênior, especialista):** o CAGED não informa a senioridade. Os níveis
foram estimados pela posição na faixa salarial de cada recorte: P25, mediana, P75 e P90.

**Confiabilidade:** números só aparecem com pelo menos 30 contratações no recorte.

**Machine learning:** LightGBM comparado a uma regressão linear de referência. O modelo explica
cerca de 65% das diferenças salariais (R² de 0,65) e erra em média cerca de R\\$ 2,2 mil.
A calculadora usa a versão treinada sem a variável sexo.

**Equidade:** decomposição de Oaxaca-Blinder, que separa a parte do gap explicada pelo perfil
(cargo, escolaridade, idade, estado e horas) da parte não explicada.
""")
    st.header("Limitações")
    st.markdown("""
- **Só CLT:** profissionais PJ, bônus, PLR e benefícios não estão no CAGED.
- **Só contratações:** o CAGED mostra quem foi contratado, não o salário de quem já está empregado.
- **Sem senioridade declarada:** os níveis são estimativas.
- **Cargos genéricos:** o CBO junta funções diferentes sob o mesmo código (por exemplo, engenheiro
  de software e engenheiro de dados).
- **Porte da empresa:** veio vazio nos microdados de 2026 e não foi usado.
- **Gap não explicado:** inclui fatores que o CAGED não mede, como experiência e negociação, e
  não deve ser lido como prova de discriminação.
""")


# ---------- Rodapé ----------
st.divider()
st.caption("Fonte: Novo CAGED (MTE), jan–out/2026. Projeto aberto de Thiago Oliveira.")
