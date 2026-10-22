# Off-the-shelf ViTPose-L models of Jahn et al. (2025; five released splits), evaluated without fine-tuning (test only).
_base_ = ['../supervised_only/vitpose_large.py']

test_dataloader = dict(batch_size=16)
