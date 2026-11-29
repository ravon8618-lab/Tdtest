# H3 Studio

Interface para geração de vídeo e áudio com **MiniMax-H3** ou checkpoints compatíveis, como **10Eros Max 8stepTurbo (int8 HQ)**. A interface pode ficar no Netlify; quem carrega os pesos e gera os vídeos é o motor Python em uma máquina com GPU.

## Estrutura do repositório

- `src/`, `index.html`, `server.ts`: interface web React + servidor de desenvolvimento/ponte em Node.
- `python/server.py`, `python/engine.py`, `python/requirements.txt`: motor Python puro (`diffusers` + `ModularPipeline`) com suporte a checkpoints `.safetensors` únicos (`H3_TRANSFORMER_FILE`) e offload para GPUs menores.
- `notebooks/H3_Studio_Kaggle_Colab.ipynb`: notebook pronto para clonar este repositório no **Kaggle** ou **Google Colab** com GPU.
- `notebooks/H3_Publicar_GitHub_Colab.ipynb`: notebook independente para enviar o ZIP pelo Colab e publicar o código em uma nova branch GitHub.

## Como rodar no Kaggle ou Colab

1. No site, abra **Motor Python** e baixe **Notebook GPU** e **Baixar projeto ZIP**. Use o notebook atualizado, não uma cópia com saídas antigas.
2. Importe o notebook, ative uma GPU e habilite a internet no Kaggle. Se for usar pesos privados do Hugging Face, configure `HF_TOKEN` nos Secrets. Para testar sem downloads de pesos, escolha `ENGINE_MODE = demo`.
3. Na célula 1, escolha `SOURCE = zip` para testar sem publicar. No Kaggle, adicione o ZIP como entrada e preencha `ZIP_PATH`; no Colab, você pode escolher o arquivo quando solicitado. Se o código já estiver no GitHub, use `SOURCE = github`, informe `GITHUB_REPO` e a `BRANCH` atualizada.
4. Execute as células de **1 a 5**. Use um token de sessão privado no campo oculto ou configure `H3_TOKEN` nos Secrets (obrigatório no Kaggle em lote). A célula 5 mostra apenas o endereço do túnel; mantenha-a em execução.
5. No site, abra **Motor Python**, cole o endereço mostrado, informe o mesmo token e selecione **Conectar nesta aba**. Refaça a conexão quando o notebook reiniciar ou a aba for recarregada.

Para o primeiro teste real, use **Texto → Vídeo**, a resolução **Rascunho**, a duração mínima, uma amostra e nenhum LoRA. Se o processo antigo ainda estiver rodando, encerre-o e abra uma nova sessão com o código atualizado.

## Modelos e ajustes

- Coloque checkpoints `.safetensors` na pasta `diffusion_models` e LoRAs H3 na pasta `loras` indicadas na célula 4. No Estúdio, abra **Ajustes avançados → Atualizar catálogo**. Para usar referências, selecione um checkpoint `ref2va`.
- Use até quatro LoRAs lineares H3 (pares `lora_A`/`lora_B` ou `lora_down`/`lora_up`), cada um com força própria. Você também pode indicar um arquivo do Hugging Face no formato `autor/repo::arquivo.safetensors`.
- Ajuste passos, seed, até quatro amostras por envio e os shifts de vídeo e áudio. Vídeo H3 usa o sampler Euler nativo e CFG fixo em 1; o controle de CFG de imagens se aplica quando o pipeline de imagem o oferece.

## Publicar o código no GitHub

Você pode extrair o ZIP e enviar os arquivos preservando as pastas. Pelo Colab, baixe **Notebook para publicar no GitHub** na aba **Motor Python**, envie o ZIP para ele, revise os arquivos e publique em uma nova branch. O repositório deve ter uma branch base com um commit inicial, e o token do GitHub deve ter permissão de escrita no conteúdo. Teste a nova branch antes de mesclar. O ZIP contém o código e os notebooks, não os pesos, mídias geradas ou credenciais.

## Como rodar localmente

### Modo interface + demonstração (Node + FFmpeg)
```bash
npm install --legacy-peer-deps
npm run dev
```
Acesse `http://127.0.0.1:3000`.

### Modo GPU local (Python)
```bash
npm install --legacy-peer-deps && npm run build
pip install -r python/requirements.txt
python python/server.py
```
Acesse `http://127.0.0.1:7860`.
