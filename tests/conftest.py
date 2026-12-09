"""Set the MKL threading layer before numpy is imported (see ohca/__init__.py): pytest imports the test modules,
and with them numpy, before ohca."""
import os

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
