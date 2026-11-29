# tillscope: a câmera confere o checkout só com as fotos de catálogo?

🌐 [English](README.md) · **Português (Brasil)**

**Uma câmera sobre o caixa. 200 produtos. Nenhum treino.**
A câmera acha cada item, dá o nome comparando com as fotos de catálogo e confere com o que o cliente registrou.

> Um estudo pessoal de **Claudio Escudero** ([claudioescudero.com](https://claudioescudero.com) · [linkedin.com/in/claudioescudero](https://www.linkedin.com/in/claudioescudero/)). Não é produto nem biblioteca.

<p align="center"><img src="docs/media/hero.jpg" width="820" alt="Um checkout com 19 produtos, cada um com bounding box e nome, ao lado das fotos de catálogo dos produtos que ele recebeu"></p>
<sub>Um checkout difícil do teste lido certo: 19 produtos, sem treino. À direita, o que a câmera viu e uma foto de catálogo do produto que ela deu como nome. Imagens: dataset RPC, CC BY-NC-SA 4.0.</sub>

## Em resumo

**A pergunta.** O self-checkout costuma precisar de um detector treinado com milhares de fotos de caixa. E se a loja só tivesse as **fotos de catálogo**? Modelos open-source dariam conta sem treino nenhum?

- ✅ **Para conferir o self-checkout, funciona.** O cliente registra; a câmera procura algo que não foi registrado. Ela pegou **89% dos itens não pagos**, com alarme falso em **5%** das compras honestas.
- ✅ Ela dá o nome certo a **90% dos produtos**, sem treino com fotos de checkout.
- ❌ **Ler a conta inteira sozinha ainda é difícil.** Um item errado estraga a conta: ela saiu inteira certa em **22%** dos 300 checkouts de teste. Se um atendente olhar os 1 ou 2 itens de que a câmera tem menos certeza, sobe para **39%**.

**Termos usados aqui:** um **checkout** é uma foto do balcão vista de cima, com 3 a 20 produtos. Uma **bounding box** é o retângulo que o detector desenha em volta de cada produto. Os **itens registrados** são o que o cliente passou no leitor do self-checkout. **Conta certa** (cAcc, a métrica principal do benchmark do RPC) quer dizer todo produto achado e com o nome certo, sem nada a mais. A **validação** (90 checkouts) serve para escolher os modelos e os pontos de corte, como a certeza mínima para não chamar o atendente. O **teste** (300 outros checkouts, que não entram nessas escolhas) mede os resultados mostrados aqui.

## Como funciona

```mermaid
flowchart LR
    T["Foto do checkout"] --> D["MM-Grounding-DINO<br/>'a product', 'a bottle', ..."]
    D --> E["DINOv2 448 + SigLIP 2<br/>vetores de cada recorte"]
    K["Fotos de catálogo<br/>4 rotações cada"] --> E2["DINOv2 448 + SigLIP 2<br/>vetores"]
    E --> M["produto mais parecido"]
    E2 --> M
    M --> R["regras de limpeza"]
    R --> B["a conta"]
    B --> V["conferência com os<br/>itens registrados"]
```

1. **Achar.** O MM-Grounding-DINO acha objetos a partir de 8 textos ("a product", "a bottle", "a box"...). Nada sobre estes produtos é ensinado a ele.
2. **Dar o nome.** Cada recorte vira dois vetores (DINOv2 em 448 px, SigLIP 2 em 384 px) e recebe o nome da foto de catálogo mais parecida. A distância entre o melhor e o segundo produto é a **margem**: pequena quer dizer "em dúvida".
3. **Limpar.** O detector às vezes erra, e três regras corrigem isso:
   - **Grupo:** uma bounding box que contém 2 ou mais bounding boxes mais confiáveis está cobrindo vários produtos de uma vez, e sai.
   - **Pedaço:** uma bounding box menos confiável, dentro de outra com o mesmo nome, é só uma parte daquele produto (o rótulo de uma garrafa, por exemplo), e sai. Com outro nome, ela fica: é um produto em cima de outro.
   - **Duplicata:** duas bounding boxes com o mesmo nome que se sobrepõem bastante contam como um produto só.
4. **Conta e conferência.** Contam-se os nomes. Os itens em dúvida vão para o atendente. Produtos empilhados (uma bounding box 90% dentro de outra) fazem a câmera pedir para espalhá-los. Com os itens registrados, qualquer coisa que eles não explicam dispara o alarme.

## Conferência do self-checkout

Aqui a câmera não lê a conta inteira. Ela só responde: **tem algo no checkout que não foi registrado?** É mais fácil: um produto escondido embaixo de outro, mas registrado, não atrapalha, e a câmera só compara cada item com os 10 a 15 itens registrados, não com 200 produtos.

**Como foi testado.** O RPC não tem registros de compra, então eles foram simulados para os 300 checkouts de teste, em três tipos de compra:

- **honesta** (300): tudo o que está no balcão foi registrado;
- **item não registrado** (1.998): um produto ficou de fora;
- **item trocado** (1.998): um produto foi registrado como outro, de outro grupo (troca de etiqueta).

**Como o alarme funciona.** A câmera dá a cada compra uma nota de suspeita. Acima de um ponto de corte, o alarme toca e um atendente vai conferir. Esse ponto é uma troca: quanto mais baixo, mais fraudes a câmera pega, mas mais clientes honestos ela para à toa.

| Compras honestas paradas à toa | Itens não registrados pegos | Itens trocados pegos |
|---|---|---|
| 1 em 100 (1%) | 21% | 17% |
| **1 em 20 (5%)** | **89%** | **88%** |
| 1 em 10 (10%) | 91% | 91% |

Lendo a linha em destaque: se a loja aceita parar à toa 1 em cada 20 clientes honestos, a câmera pega quase 9 em cada 10 itens não pagos. Querer menos alarmes falsos custa caro: com 1 em 100, ela pega só 1 em cada 5.

<p align="center"><img src="docs/media/verify.png" width="600" alt="Gráfico de linhas: itens não pagos pegos conforme a parte das compras honestas que toca o alarme. As duas linhas sobem rápido até 5%, onde a câmera pega 89%, e depois quase não mudam"></p>
<sub>A mesma troca para todos os pontos de corte. Na horizontal, a parte das compras honestas que toca o alarme; na vertical, a parte dos itens não pagos que a câmera pega. As linhas sobem rápido até 5% e depois quase não mudam: parar mais clientes honestos não ajuda muito.</sub>

- **Aguenta checkouts cheios:** 94% pegos nos fáceis, 88% nos difíceis.
- **Os alarmes falsos vêm da detecção:** um pedaço de embalagem ou um produto contado duas vezes parece "algo que não foi registrado". Se o detector fosse perfeito, com 1 em 20 ela pegaria 100% dos itens não registrados e 96% dos trocados.

> Os pontos de corte da tabela foram ajustados nos próprios checkouts de teste, para mostrar a troca com exatidão. Uma loja teria de escolher o ponto antes. Escolhido nos 90 checkouts de validação, o ponto que mirava 1 em 20 parou 8,3% das compras honestas (cerca de 1 em 12) e pegou 90% dos itens não pagos: 90 checkouts são pouco para acertar o ponto com precisão.

## Leitura da conta inteira

A tarefa mais difícil: a câmera lê a conta inteira sozinha. 300 checkouts de teste, 100 por nível de bagunça (pela contagem de itens: fácil ≤ 10, médio 11–15, difícil ≥ 16), 3.899 produtos.

| | fácil | médio | difícil | todos |
|---|---|---|---|---|
| Produtos achados pelo detector | 97,8% | 96,7% | 94,7% | 96,0% |
| Produtos com o nome certo | 90,4% | 90,2% | 88,7% | 89,6% |
| **Conta inteira certa** | **27%** | **22%** | **17%** | **22%** |
| Conta inteira certa, se toda bounding box fosse perfeita | 57% | 40% | 25% | 41% |
| Conta inteira certa, depois do atendente (1,3 item por checkout) | 51% | 37% | 30% | 39% |

<p align="center"><img src="docs/media/levels.png" width="720" alt="Gráfico de barras: checkouts com a conta inteira certa por nível de bagunça, sem e com o atendente"></p>

**Por que a conta erra** (234 contas erradas): um produto foi **perdido**, em geral embaixo de outro (98); uma **bounding box a mais**, pedaço ou duplicada (82); todas as bounding boxes certas, mas **um nome errado** (54), quase sempre uma variante parecida da mesma marca, como o leite #97 lido como #98.

<p align="center"><img src="docs/media/mistakes.jpg" width="560" alt="Um checkout com erros: pacotes de lenço de uma marca com o nome de uma variante parecida, uma bounding box sobre dois pacotes e pedaços pequenos contados como produtos, um pacote de salgadinho e uma garrafa parcialmente embaixo de outros produtos perdidos"></p>
<sub>Ciano: certo. Âmbar: nome errado, ou bounding box que não é produto. Vermelho tracejado: produto que a câmera perdeu.</sub>

**"Por favor, espalhe os produtos."** Quando há produtos empilhados, a câmera pede para espalhá-los em vez de ler a conta. Ela aceita 55% dos checkouts do RPC (cheios de propósito), e nesses a conta sai certa em 58% das vezes depois do atendente.

## A escolha dos modelos

**O detector.** Mesmos vetores e regras, cada um ajustado na validação:

| Detector | Produtos achados | Bounding boxes a mais por checkout | Conta inteira certa | Itens não pagos pegos com 5% de alarme falso |
|---|---|---|---|---|
| **MM-Grounding-DINO large** | **96,0%** | **0,74** | **22%** | **89% / 88%** |
| Grounding DINO base | 94,3% | 1,24 | 16% | 72% / 70% |
| OWLv2 base | 92,4% | 2,53 | 13% | 37% / 32% |
| LLMDet large | 84,9% | 0,86 | 9% | 75% / 74% |

O detector é o que mais pesa na conferência dos itens registrados, porque cada bounding box a mais parece um item não registrado.

**Os vetores.** Produtos com o nome certo nos checkouts de teste, dadas as bounding boxes corretas:

| Vetores | 12 fotos de catálogo por produto | Catálogo inteiro (~270 por produto) |
|---|---|---|
| DINOv2 base, 448 px | 66,5% | 71,4% |
| CLIP ViT-L/14-336 | 76,8% | 83,4% |
| SigLIP 2 so400m, 384 px | 87,6% | 91,1% |
| **DINOv2 448 + SigLIP 2** | 89,8% | **92,0%** |

- **O SigLIP 2 é o melhor modelo sozinho.** Catálogo de estúdio e checkout são cenas diferentes, e os modelos treinados com pares de imagem e texto aguentam melhor essa mudança que o DINOv2. O par ganha de cada um sozinho.
- **A resolução importou e o tamanho não:** DINOv2 224 → 448 px rendeu 7 pontos; as versões giant do DINOv2 e do SigLIP 2 não renderam nada.
- **Mais fotos de catálogo ajudam** (1 por produto → 31%, 12 → 90%, todas → 92%), e **a câmera de cima não é a melhor**: no prato giratório a garrafa fica em pé, e de cima ela é só uma tampa. Só a câmera de 45° acerta 90%.

<p align="center">
  <img src="docs/media/views.png" width="420" alt="Produtos com o nome certo conforme as fotos de catálogo por produto: 31% com 1, 92% com todas">
  <img src="docs/media/cameras.png" width="420" alt="Produtos com o nome certo por câmera do catálogo: todas 92%, 45 graus 90%, 30 graus 85%, de lado 70%, de cima 68%">
</p>

## O que deu errado no caminho

| Problema | O que foi feito |
|---|---|
| O plano supunha só vistas de lado, mas uma câmera do catálogo do RPC olha de cima | Virou um teste: a câmera de cima sozinha é pior que a de 45° |
| O DINOv2 sozinho deu o nome certo a só 59% dos produtos | SigLIP 2, 448 px, o par e o catálogo inteiro: 92% |
| O detector marcou pedaços e grupos de produtos | As regras de limpeza de "grupo" e "pedaço" |
| Um produto perdido estraga a conta inteira (22% certas) | A câmera pede para espalhar os produtos, e o estudo mede a tarefa mais fácil: conferir os itens registrados |
| Um limiar que mirava 5% de alarme falso na validação deu 8,3% no teste | Poucos checkouts honestos na validação; o README mostra os dois |
| A API de linhas da Hugging Face respondeu 429 depois de uma rajada de downloads | Uma requisição a cada 0,4 s, com o token da Hugging Face |

## Os dados

[RPC, Retail Product Checkout](https://rpc-dataset.github.io/) ([arXiv 1901.07249](https://arxiv.org/abs/1901.07249)), CC BY-NC-SA 4.0, pela cópia livre na Hugging Face [`benjamintli/retail-product-checkout`](https://huggingface.co/datasets/benjamintli/retail-product-checkout). São 200 produtos de 17 grupos, fotografados num prato giratório por quatro câmeras (53.739 fotos de catálogo) e jogados sobre uma placa branca de 80 × 80 cm, vistos de cima (30 mil checkouts, cada produto anotado).

O estudo usa 2.400 fotos de catálogo (12 por produto, 3 por câmera) e 390 checkouts (90 de validação, 300 de teste), cerca de 0,4 GB, além do catálogo inteiro (9,2 GB, lido no Kaggle). A cópia da Hugging Face não traz o nível de bagunça, então os níveis saem da contagem de itens; cada cesta foi fotografada duas ou três vezes, então a amostra fica com uma foto por cesta. Os nomes dos produtos são anônimos (`35_instant_drink`), por isso as imagens mostram números.

## Os modelos

Todos prontos; nenhum foi treinado nem ajustado para este estudo.

| Modelo | Papel |
|---|---|
| **MM-Grounding-DINO** large ([`openmmlab-community/mm_grounding_dino_large_all`](https://huggingface.co/openmmlab-community/mm_grounding_dino_large_all)) | Achar cada produto a partir de textos |
| **DINOv2** base ([`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base)), em 448 px | Vetores que veem o detalhe visual |
| **SigLIP 2** so400m ([`google/siglip2-so400m-patch16-384`](https://huggingface.co/google/siglip2-so400m-patch16-384)) | Vetores que veem o que o objeto é |
| Comparados | OWLv2 ([`google/owlv2-base-patch16-ensemble`](https://huggingface.co/google/owlv2-base-patch16-ensemble)), Grounding DINO ([`IDEA-Research/grounding-dino-base`](https://huggingface.co/IDEA-Research/grounding-dino-base)), LLMDet ([`iSEE-Laboratory/llmdet_large`](https://huggingface.co/iSEE-Laboratory/llmdet_large)); DINOv2 large e giant, CLIP ViT-B/32 e ViT-L/14-336, SigLIP 2 giant |

## Como reproduzir

Linux ou macOS, Python 3.12 e [uv](https://docs.astral.sh/uv/). A detecção e os vetores pedem uma GPU; o resto roda na CPU.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

python scripts/01_fetch.py index      # rótulos das 83.739 linhas (~45 min, com pausas)
python scripts/01_fetch.py select     # 12 fotos de catálogo por produto, 390 checkouts
python scripts/01_fetch.py download   # as fotos, ~0,4 GB (~40 min, com pausas)

python scripts/02_detect.py                              # MM-Grounding-DINO (T4: 1,8 s por checkout)
python scripts/03_embed.py dinov2-448 siglip2-384        # vetores de cada recorte (T4: ~45 min)
python scripts/03b_embed_full_catalog.py dinov2-448      # o catálogo inteiro (T4: 99 min)
python scripts/03b_embed_full_catalog.py siglip2-384     # (T4: 199 min)
python scripts/04_recognize.py                           # todas as escolhas, na validação
python scripts/05_evaluate.py                            # leitura da conta, no teste
python scripts/07_verify.py                              # conferência dos itens registrados, no teste
python scripts/06_figures.py                             # as imagens deste README
```

- **Outros detectores:** defina `TILLSCOPE_DETECTOR` como `owlv2`, `grounding-dino` ou `llmdet` e rode os passos 2 a 5 e 7; os arquivos dele ganham um sufixo, por exemplo `results_test_owlv2.json`.
- Os modelos são baixados no primeiro uso: MM-Grounding-DINO 1,4 GB, DINOv2 0,35 GB, SigLIP 2 4,5 GB. O passo 3b lê os arquivos Parquet do catálogo (9,2 GB) um por vez e precisa do `pyarrow`.
- **Numa GPU grátis do Kaggle:** o [`scripts/kaggle/run_on_kaggle.py`](scripts/kaggle/run_on_kaggle.py) roda os passos 2 e 3 num notebook privado numa T4 e baixa os resultados (opções: nomes de modelo, `--full <modelo>`, `--detect <detector ...>`). Foi assim que este estudo os rodou; os passos 4 a 7 rodaram na CPU de um notebook.

## Para usar nas suas fotos

O [`scripts/tillscope.py`](scripts/tillscope.py) roda o pipeline no seu catálogo (uma pasta por produto, algumas fotos de cada; 45° é o que mais ajuda) e nas suas fotos de checkout:

```bash
python scripts/tillscope.py build-catalog meu_catalogo/ --out meu_catalogo.npz
python scripts/tillscope.py check checkout.jpg --catalog meu_catalogo.npz --expect registrados.txt --out conferida.jpg
```

Ele lista os produtos, aponta as diferenças com os itens registrados (`! on the checkout but not rung up: 1 x 107_milk`), desenha em âmbar os itens em dúvida e pede para espalhar os produtos empilhados.

## Organização do repositório

```
scripts/
  01_fetch.py … 07_verify.py   o estudo, um passo cada, parâmetros no topo
  03b_embed_full_catalog.py    vetores do catálogo inteiro (GPU)
  tray.py                      nome, regras de limpeza, conta e pareamento (compartilhado)
  tillscope.py                 para usar nas suas fotos
  kaggle/                      opcional: passos 2 e 3 numa GPU do Kaggle
docs/media/                    as imagens deste README
```

## Limitações

- **Um dataset:** 200 produtos chineses, uma câmera, uma placa branca e fotos de catálogo de estúdio. Uma loja de verdade tem outra luz, outros balcões e milhares de produtos.
- **Uma amostra:** 300 checkouts de teste, com os níveis tirados da contagem de itens.
- **Registros e atendente simulados:** um item omitido ou trocado por caso, sempre por outro grupo. A fraude de verdade pode ser diferente (vários itens, uma variante parecida do mesmo grupo).
- **A regra de espalhar é medida, não executada:** no RPC não dá para rearrumar um checkout.
- **Hardware:** a detecção e os vetores pedem GPU (cerca de 5 h numa T4 para o catálogo inteiro).

## Créditos e licenças

- **Código:** © 2026 Claudio Escudero, [CC BY-NC 4.0](LICENSE), só uso não comercial.
- **Dados:** [RPC](https://rpc-dataset.github.io/) (Wei, Cui, Yang, Wang e Liu, *RPC: A Large-Scale Retail Product Checkout Dataset*, 2019), CC BY-NC-SA 4.0, pela cópia da Hugging Face de `benjamintli`. As imagens em `docs/media/` são adaptadas do RPC e continuam CC BY-NC-SA 4.0.
- **Modelos:** MM-Grounding-DINO (Zhao et al., *An Open and Comprehensive Pipeline for Unified Object Grounding and Detection*, 2024), DINOv2 (Oquab et al., 2023) e SigLIP 2 (Tschannen et al., 2025); comparados: OWLv2 (Minderer, Gritsenko e Houlsby, NeurIPS 2023), Grounding DINO (Liu et al., 2023), LLMDet (Fu et al., CVPR 2025), todos Apache-2.0, e CLIP (Radford et al., 2021, MIT); todos pelo 🤗 Transformers. Os pesos são baixados dos autores, não redistribuídos.
- **Estudo irmão:** [skuscope](https://github.com/escudero/skuscope), a mesma ideia de "achar e depois dar o nome pelas fotos de catálogo", nas gôndolas.
