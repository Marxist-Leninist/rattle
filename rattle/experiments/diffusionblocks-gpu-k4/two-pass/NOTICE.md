# Attribution and scope

The experiment source accompanies the Apache-2.0 public Rattle fork; the
included LICENSE is the exact fork license. This is independent research
and is not an official Anthropic or Sakana AI release.

Method reference: Makoto Shing, Masanori Koyama and Takuya Akiba,
*DiffusionBlocks: Block-wise Neural Network Training via Diffusion
Interpretation*, arXiv:2506.14202v4, https://arxiv.org/abs/2506.14202v4.
Project: https://pub.sakana.ai/diffusionblocks/ and
https://github.com/SakanaAI/DiffusionBlocks. The experiment is a small
independent adaptation, not a copy of its model/checkpoint or a reproduction
of its full reported training, architecture or results.

Dataset: Salesforce WikiText-2 raw v1, original English Wikipedia article
splits, public revision b08601e04326c79dfdd32d625aee71d232d685c3
https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1.
The dataset card lists CC BY-SA 3.0 and GFDL. The raw corpus and text samples
are intentionally not redistributed. The supplied article-offset and hash
manifest is solely a provenance/reproduction receipt. Dataset attribution
and license are distinct from the source-code license. The small learned
weights are made public as experimental model artifacts; this release does
not claim to relicense the underlying WikiText articles or resolve
independent licensing questions about learned weights.
