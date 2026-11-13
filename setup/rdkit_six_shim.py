"""Provide `rdkit.six`, which PyTDC imports but modern RDKit no longer ships.

Every PyTDC release from 0.4.0 through 1.1.15 has this at the top of
`tdc/chem_utils/oracle/oracle.py`:

    from rdkit.six import iteritems

`rdkit.six` was a vendored copy of the `six` package that RDKit dropped years
ago, so with the RDKit module on DRAC that import fails. PyTDC wraps the whole
block in a bare `except:` and re-raises as
"Please install rdkit by 'conda install -c conda-forge rdkit'!", which hides the
real cause -- every `tdc.Oracle(...)` call fails with a message about a package
that is in fact installed and working.

Registering the module in sys.modules is enough: `from rdkit.six import X`
checks sys.modules before touching the filesystem, so rdkit itself is not
imported here and interpreter startup stays cheap.

Installed into the venv's site-packages together with a .pth file that imports
it, so it applies to every interpreter in the venv and survives `pip install`
of PyTDC. See setup/01_make_env.sh.
"""

import sys
import types

if "rdkit.six" not in sys.modules:
    _six = types.ModuleType("rdkit.six")
    _six.__doc__ = "Compatibility shim; see setup/rdkit_six_shim.py"

    _six.PY2 = False
    _six.PY3 = True
    _six.string_types = (str,)
    _six.integer_types = (int,)
    _six.text_type = str
    _six.binary_type = bytes

    def iteritems(d, **kw):
        return iter(d.items(**kw))

    def iterkeys(d, **kw):
        return iter(d.keys(**kw))

    def itervalues(d, **kw):
        return iter(d.values(**kw))

    _six.iteritems = iteritems
    _six.iterkeys = iterkeys
    _six.itervalues = itervalues

    sys.modules["rdkit.six"] = _six
