import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
p = 'notebooks/customer_segmentation_analysis.ipynb'
nb = nbformat.read(p, as_version=4)
ep = ExecutePreprocessor(timeout=120, kernel_name='python3')
ep.preprocess(nb, {'metadata': {'path': './'}})
nbformat.write(nb, p)
print('Notebook executed')
