# PRISM Classroom Generator v7

**PRISM — Personas and Requirements for Intersectional Software Modeling**

Esta versão do PRISM foi preparada para a atividade em sala de aula com baixa dependência de internet. O objetivo do PRISM nesta atividade é **apenas gerar pacotes com duas personas automáticas** para um cenário escolhido.

Ele **não** coleta persona manual e **não** coleta avaliação. A persona manual e outras atividades da disciplina são feitas fora do PRISM.

---

## O que mudou na v4

Esta versão prioriza uso em sala com Mac e baixa dependência de internet:

1. o cabeçalho foi reposicionado para não ficar coberto pelo topo do Streamlit;
2. a tela agora usa fundo claro, mesmo quando o navegador/Streamlit está em modo escuro;
3. a geração mostra uma barra de progresso própria, com mensagens de etapa, porque o indicador nativo “Running...” do Streamlit é pequeno e fica pouco visível.

Também foram adicionados:

- botão **Testar conexão com Ollama** na barra lateral;
- timeout configurável para chamadas ao Ollama;
- mensagens de erro mais claras quando o Ollama não está rodando ou demora demais;
- progresso por etapas: persona sem dataset, índice do dataset, persona com dataset e salvamento do pacote.

---

## O que o PRISM faz

Para cada cenário, o PRISM gera:

- uma persona no `no-dataset baseline setting`;
- uma persona no `document-grounded setting`;
- um código de pacote, como `PACOTE-004`;
- uma versão limpa das personas como **Persona sem dataset** e **Persona com dataset**;
- um manifesto privado indicando os metadados de geração das personas com e sem dataset.

Para os alunos e avaliadores, use somente:

```text
PACOTE-XXX
Persona sem dataset
Persona com dataset
```

Não exponha durante a coleta:

```text
com dataset
sem dataset
RAG
document-grounded setting
no-dataset baseline setting
documentos recuperados
evidence trace
âncoras internas
```

---

## Dataset incluído

Este pacote já vem com o índice RAG completo em:

```text
data/rag_index_ready_v3.jsonl
```

Esse é o arquivo correto para o PRISM usar no modo com dataset. Ele contém os 2.710 registros do dataset final revisado com campos textuais preenchidos.

Também foram incluídos arquivos de apoio em:

```text
data/source_dataset_v3/
```

Esses arquivos servem para documentação e inspeção do dataset, mas o arquivo principal usado pelo PRISM é:

```text
data/rag_index_ready_v3.jsonl
```

---

## Requisitos

- Python 3.10+
- Ollama instalado
- Modelo local baixado, por exemplo:

```bash
ollama pull qwen2.5:3b
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

---

## Como rodar no macOS

Dentro da pasta do PRISM:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Acesse no navegador:

```text
http://localhost:8501
```

Para os alunos acessarem na mesma rede, descubra o IP local do Mac:

```bash
ipconfig getifaddr en0
```

Se não aparecer nada, tente:

```bash
ipconfig getifaddr en1
```

Depois os alunos acessam:

```text
http://SEU-IP:8501
```

---

## Como rodar em Linux/macOS com script

```bash
chmod +x start_prism.sh
./start_prism.sh
```

Windows:

```bat
start_prism.bat
```

---

## Fluxo em sala

1. Escolha um cenário no PRISM.
2. Clique em **Gerar Persona sem dataset e Persona com dataset**.
3. Use ou baixe o texto gerado para a atividade.
4. Mantenha os rótulos **Persona sem dataset** e **Persona com dataset**.
5. Não edite o texto das personas.
6. Ao final, exporte o `manifest_all_packages.csv` para acompanhar os pacotes gerados e seus metadados.

---

## Arquivos gerados

Para cada pacote, o PRISM cria:

```text
outputs/PACOTE-XXX/
  personas_geradas.txt
  personas_geradas.md
  personas_limpas.json
  manifesto_privado.json
```

Também cria um manifesto geral:

```text
outputs/manifest_all_packages.csv
```

Esse CSV registra:

- código do pacote;
- cenário;
- rótulo mostrado ao aluno (`Persona sem dataset` ou `Persona com dataset`);
- origem real (`no_dataset_baseline` ou `document_grounded`);
- ordem de exibição;
- modelo;
- versão do prompt;
- versão do dataset;
- modo do índice RAG;
- se usou cache.

---

## Pré-geração de cache

Para reduzir risco na aula, gere o cache antes:

```bash
python pregenerate_cache.py --rag-index data/rag_index_ready_v3.jsonl
```

Depois, durante a aula, mantenha a opção **Usar cache quando disponível** ativada.

Se quiser impedir chamadas ao modelo durante a aula, ative **Modo somente cache** na barra lateral. Nesse modo, o PRISM só entrega gerações já existentes no cache.

---

## Por que a geração pode parecer demorada?

A geração completa sem cache faz quatro chamadas ao modelo local:

1. anchors da persona sem dataset;
2. texto final da persona sem dataset;
3. anchors da persona com dataset;
4. texto final da persona com dataset.

Em Mac sem GPU dedicada, isso pode levar vários minutos. Por isso, para a aula, o caminho mais seguro é pré-gerar cache antes e usar **Modo somente cache** durante a atividade.

---

## Problemas comuns

### A tela fica em “Running...” por muito tempo

Provavelmente o modelo local ainda está gerando. Na v4, acompanhe a barra de progresso laranja dentro da página. Se demorar demais, use cache ou aumente o timeout na barra lateral.

### Não conecta ao Ollama

Abra o aplicativo do Ollama ou rode:

```bash
ollama serve
```

Depois teste na barra lateral com **Testar conexão com Ollama**.

### O modelo não foi encontrado

Rode:

```bash
ollama pull qwen2.5:3b
```

### A coleta em sala precisa ser estável

Antes da aula:

```bash
python pregenerate_cache.py --rag-index data/rag_index_ready_v3.jsonl
```

Na aula, ative:

```text
Usar cache quando disponível
Modo somente cache
```

---

## Observação metodológica

O PRISM randomiza a ordem de exibição das duas personas. Por isso, em um pacote a **Persona sem dataset** pode ser a persona com dataset e em outro pacote a **Persona sem dataset** pode ser a persona sem dataset.

O arquivo que preserva esse mapeamento é o manifesto privado. Ele deve ser guardado para a análise posterior do estudo.

## Notas da versão v6

Esta versão usa o **modo rápido de sala de aula**: em vez de quatro chamadas ao modelo, o PRISM faz duas chamadas principais ao Ollama:

1. Persona sem dataset.
2. Persona com dataset.

Isso reduz a chance de travar em computadores Mac e facilita o uso em sala. A interface também removeu a barra lateral editável: os caminhos, modelo e índice são detectados automaticamente. Para conferir o ambiente, use o botão **Verificação técnica → Testar Ollama e modelo**.

Se quiser trocar o modelo sem editar o código, rode antes de abrir o Streamlit:

```bash
export OLLAMA_MODEL="qwen2.5:3b"
```

ou:

```bash
export OLLAMA_MODEL="qwen2.5:3b"
```


---

## Observação da v7

A v7 usa oficialmente o modelo local menor:

```bash
ollama pull qwen2.5:3b
```

Também deixou de forçar saída JSON na geração. As personas agora são geradas como texto estruturado, o que tende a ser mais estável no Mac e mais adequado para leitura e download.

O status da geração aparece logo abaixo do botão **Gerar Persona sem dataset e Persona com dataset**.

## Atualização v8: dados para geração das personas criado pelo grupo

Nesta versão, o PRISM não depende mais de cenários fechados no fluxo principal. O grupo preenche um dados para geração das personas com:

- nome do sistema ou app;
- descrição do sistema;
- usuário focal;
- tarefa ou situação principal;
- barreiras de acessibilidade/interação;
- aspectos de diversidade, inclusão ou privacidade;
- cuidados para evitar estereótipos.

Os cenários em `scenarios.json` continuam disponíveis apenas como exemplos para preencher o dados para geração das personas.


## Atualização v10

Esta versão remove os exemplos pré-preenchidos do fluxo principal. Os grupos devem criar o dados para geração das personas do sistema/persona diretamente na interface.

A tela foi simplificada para reduzir carga cognitiva: o dados para geração das personas mantém apenas os campos necessários para o pacote de personas, e a geração/progresso permanece na coluna da direita. O logo USES voltou ao cabeçalho.


## Atualização v11: nomes da interface

A interface passou a usar os títulos **Dados para geração das personas** e **Gerar pacote de personas**, evitando o termo “briefing” para facilitar o uso por estudantes iniciantes.

## Área do pesquisador protegida

Por padrão, a interface mostrada aos alunos não exibe a área do pesquisador, o manifesto privado nem a verificação técnica.

Para abrir o modo pesquisador, acesse a URL com o parâmetro `admin`:

```text
http://localhost:8501/?admin=prism-admin
```

Em outro computador na mesma rede:

```text
http://IP_DO_MAC:8501/?admin=prism-admin
```

Você pode trocar a chave antes de rodar o PRISM:

```bash
export PRISM_ADMIN_KEY="minha-chave"
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Aí o acesso fica:

```text
http://localhost:8501/?admin=minha-chave
```

Também é possível forçar o modo pesquisador por variável de ambiente:

```bash
export PRISM_SHOW_ADMIN=1
```
