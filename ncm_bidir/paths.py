"""Import paths: the original NCM code (ncm_mac/src, ncm_mac/concept_study) is used unchanged; shim/ supplies
torchvision.datasets.MNIST (the only torchvision use) from the raw MNIST files, since torchvision is not installed here."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NCM = os.path.normpath(os.path.join(HERE, "..", "ncm_mac"))
RESULTS = os.path.join(HERE, "results")
for p in (os.path.join(NCM, "concept_study"), os.path.join(NCM, "src"), os.path.join(HERE, "shim")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.makedirs(RESULTS, exist_ok=True)
