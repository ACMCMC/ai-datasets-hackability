"""Runs a DetectorScope stage (`python -m hackability.ds_nograd detectorscope.train_sae ARGS...`) with the weights of its activation extractor frozen. The library's HFExtractor runs the language model without torch.no_grad, so a live
extraction (train_sae --do_extract_activations) keeps an autograd graph of every document batch and fills the GPU (88 GiB per process here); frozen weights and eval mode give the same activations and no graph."""
import runpy
import sys

from detectorscope.model.extractor import HFExtractor

init = HFExtractor.__init__


def frozen(self, *args, **kwargs):
    init(self, *args, **kwargs)
    if not self.tokenizer_only:
        self.model.eval().requires_grad_(False)


HFExtractor.__init__ = frozen
if __name__ == "__main__":
    module = sys.argv[1]
    sys.argv = [module] + sys.argv[2:]
    runpy.run_module(module, run_name="__main__")
