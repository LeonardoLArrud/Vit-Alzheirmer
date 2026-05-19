# DA-ViT para classificacao de Alzheimer

Pipeline em Python para treinar, avaliar e visualizar um modelo DA-ViT do zero e pre-treinado ( Deformable Multi-Head Self-Attention Vision Transformer model) em imagens de MRI, base de dados ADNI.

## Estrutura

- `main.py`: executa o fluxo completo.
- `preparar_dados.py`: leitura das imagens e `DataLoader`.
- `modelo_da_vit.py`: modelo DA-ViT do zero.
- `embeddings_patches.py`: divisao da imagem em patches.
- `atencao_deformavel.py`: atencao multi-head com offsets aprendiveis.
- `treinar.py`: treino e salvamento do melhor modelo.
- `avaliar.py`: metricas, matriz de confusao e ROC.
- `otimizacao_bayesiana.py`: busca bayesiana de hiperparametros.
- `explicabilidade.py`: mapa de atencao.
- `converter_adni.py`: conversao DICOM para JPEG.
- `main_vit_pre_treinado`: usando vit pre-treinado para gerar o DA-Vit.

## Dados

A pasta de dados deve ter uma subpasta por classe:

```text
data/
  NonDemented/
  VeryMildDemented/
  MildDemented/
  ModerateDemented/
```

## Uso

O fluxo executa nesta ordem:

1. Converte DICOM.
2. Roda otimizacao.
3. Treina o modelo.
4. Avalia o modelo.
5. Gera o mapa de atencao.

## Saidas

- `best_model.pth`: melhor checkpoint.
- `outputs/confusion_matrix.png`: matriz de confusao.
- `outputs/roc_curves.png`: curvas ROC.
- `outputs/attention_overlay.png`: mapa de atencao.
