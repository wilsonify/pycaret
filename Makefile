PYTHON ?= python
SPHINXBUILD ?= $(PYTHON) -m sphinx
DOCS_SRC := docs/source
DOCS_OUT := docs/_build/html
DIST_DIR := dist

.PHONY: all docs package test check links linkcheck clean

all: docs package

docs:
	$(SPHINXBUILD) -b html $(DOCS_SRC) $(DOCS_OUT)
	$(PYTHON) -c "open('$(DOCS_OUT)/.nojekyll', 'w').close()"

package:
	$(PYTHON) -m build --no-isolation --outdir $(DIST_DIR)

test:
	$(PYTHON) -m pytest tests

check: docs package
	$(PYTHON) -m compileall -q pycaret

links linkcheck:
	$(SPHINXBUILD) -b linkcheck $(DOCS_SRC) docs/_build/linkcheck

clean:
	rm -rf docs/_build $(DIST_DIR) build *.egg-info .pytest_cache
