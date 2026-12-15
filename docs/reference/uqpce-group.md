---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# UQPCEGroup

```{eval-rst}
.. autoclass:: uqpce.mdao.uqpcegroup.UQPCEGroup
    :members:
```

```{code-cell} ipython3
:tags: [remove-input]
import openmdao.api as om
from uqpce.mdao.uqpcegroup import UQPCEGroup

uqgroup_opts = UQPCEGroup().options
for key in list(om.Group().options):
    uqgroup_opts.undeclare(key)
om.show_options_table(uqgroup_opts)
```

# MultiUQPCEGroup

```{eval-rst}
.. autoclass:: uqpce.mdao.uqpcegroup.MultiUQPCEGroup
    :members:
```

```{code-cell} ipython3
:tags: [remove-input]
import openmdao.api as om
from uqpce.mdao.uqpcegroup import MultiUQPCEGroup

multi_uqgroup_opts = MultiUQPCEGroup().options
for key in list(om.Group().options):
    multi_uqgroup_opts.undeclare(key)
om.show_options_table(multi_uqgroup_opts)
```