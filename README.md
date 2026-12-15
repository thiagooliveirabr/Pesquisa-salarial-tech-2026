# 📊 Pesquisa Salarial Tech Brasil 2026

**Quanto o mercado de tecnologia paga, e se paga de forma justa.**

Pesquisa salarial aberta e gratuita do mercado de tecnologia brasileiro, construída com dados públicos oficiais (Novo CAGED), ciência de dados e machine learning. O formato é o das pesquisas de consultoria, mas com dados reais, código aberto e metodologia transparente.

🔗 **Acesse o site:** https://pesquisa-salarial-tech-2026.streamlit.app

📓 **Notebook com a análise completa:** [Kaggle](https://www.kaggle.com/code/thiagodoliv/termometro-salarial)

---

## Principais achados

1. **Uma contratação em tech paga cerca do dobro** da mediana nacional de contratações.
2. **Mulheres foram 21% das contratações e entraram ganhando 10,8% menos.** Só 13% dessa diferença se explica por cargo, escolaridade, idade ou estado. **Os outros 87% não se explicam pelo perfil** (decomposição de Oaxaca-Blinder).
3. **Fechar essa diferença custaria cerca de R$ 308 milhões por ano**, o equivalente a **1,9% da folha** de contratação de tech.
4. **O cargo define o teto da carreira:** em desenvolvimento, o salário de contratação cresce cerca de 2,5x ao longo da carreira; em help desk, fica praticamente estável.
5. **O trabalho remoto não nivelou os salários:** para o mesmo cargo e perfil, o Nordeste paga de 23% a 36% menos que São Paulo.
6. **O diploma ainda pesa:** no mesmo cargo, pós-graduação soma cerca de 21% e mestrado cerca de 38% em relação ao superior completo. O doutorado quase não soma sobre o mestrado.
7. **A IA reproduzia o machismo do mercado:** um modelo treinado com esses dados estimava 11% a menos para mulheres com perfil idêntico. A calculadora final foi treinada sem a variável sexo, com perda de precisão de só R$ 18 por previsão.

---

## O que o site oferece

- **Painel com filtros cruzados:** cargo, estado, setor da empresa, escolaridade e faixa de idade.
- **Salário por nível (estimado):** júnior, pleno, sênior e especialista para qualquer recorte.
- **Calculadora de salário de mercado** com machine learning e **compa-ratio** da oferta.
- **Relatório** com as análises de negócio: demanda × salário, dispersão, escolaridade, carreira, equidade de gênero e geografia.
- **Tabela completa para download** (CSV).

---

## Dados e metodologia

| Etapa | O que foi feito |
|---|---|
| **Fonte** | Microdados não identificados do Novo CAGED (Ministério do Trabalho e Emprego), jan–out/2026 |
| **Coleta** | Download automatizado de 10 meses de microdados direto do FTP do governo (cerca de 40 milhões de registros) |
| **Recorte** | Contratações CLT nos grupos CBO 212 (profissionais de informática), 317 (técnicos de informática) e 1425 (gerentes de TI) |
| **Limpeza** | Exclusão de contratos intermitentes, de tempo parcial e de aprendiz, salários zerados e valores extremos (1% e 99%). Base final: **189.960 contratações** |
| **Pesquisa salarial** | Percentis (P25, mediana, P75, P90) por cargo, estado, setor, escolaridade e idade, com mínimo de 30 contratações por recorte |
| **Machine learning** | Regressão linear (modelo base) vs. LightGBM, com explicabilidade via SHAP |
| **Equidade** | Decomposição de Oaxaca-Blinder e análise de viés algorítmico |

### Desempenho dos modelos

| Modelo | Erro médio (MAE) | R² |
|---|---|---|
| Chute pela mediana (referência) | R$ 3.719 | – |
| Regressão linear | R$ 2.383 | 0,598 |
| LightGBM | R$ 2.179 | 0,657 |
| **LightGBM sem a variável sexo (usado no site)** | **R$ 2.197** | **0,653** |

O que mais pesa no salário, segundo o SHAP: **cargo**, depois **escolaridade** e **idade** (como indicador indireto de experiência), seguidos de **estado**.

---

## Limitações

- **Só CLT:** profissionais PJ, bônus, PLR e benefícios não estão no CAGED.
- **Só contratações:** mostra quanto o mercado paga para contratar, não o salário de quem já está empregado.
- **Sem senioridade declarada:** os níveis júnior, pleno, sênior e especialista são estimados pela posição na faixa salarial (P25, mediana, P75 e P90).
- **Cargos genéricos:** o CBO tem 26 códigos de TI e junta funções diferentes sob o mesmo código (por exemplo, engenheiro de software e engenheiro de dados). Diretores de tecnologia e cargos de dados, produto e design classificados em outros códigos podem não estar incluídos.
- **Porte da empresa:** veio vazio (código "ignorado") em 100% dos microdados de 2026 e não foi usado.
- **Gap não explicado:** inclui fatores que o CAGED não mede, como experiência real e negociação, e não deve ser lido como prova de discriminação.

---

## Estrutura do repositório

| Arquivo | Conteúdo |
|---|---|
| `app.py` | Código do site (Streamlit) |
| `base_site.csv.gz` | Base tratada com as 189.960 contratações (sem identificação) |
| `modelo_justo.txt` | Modelo LightGBM treinado sem a variável sexo |
| `config_modelo.json` | Configuração do modelo e dicionários de cargos, estados e escolaridade |
| `tabela_*.csv`, `curva_*.csv`, `funil_*.csv` | Tabelas de resultados da pesquisa |
| `requirements.txt` | Bibliotecas necessárias |

### Como rodar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Autor

**Thiago Oliveira**, HRBP com mais de 10 anos em empresas de tecnologia e fintech, em transição para Ciência de Dados e People Analytics. Este projeto une as duas pontas: a pergunta de negócio de RH e as ferramentas de dados para respondê-la.
