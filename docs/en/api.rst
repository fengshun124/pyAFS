API reference
=============

Use ``from pyafs import afs`` for one order. See the :doc:`user-guide`
for output columns and the :doc:`migration` guide for 0.2 scripts.

.. autosummary::
   :nosignatures:

   pyafs.afs
   pyafs.AFSConfig
   pyafs.AFSResult
   pyafs.AFSDiagnostics
   pyafs.AFSComparison
   pyafs.plotting.plot_comparison
   pyafs.legacy.afs

Fit an order
------------

.. autofunction:: pyafs.afs

Configuration
-------------

.. autoclass:: pyafs.AFSConfig
   :members: resolve

.. autoclass:: pyafs.config.LoessConfig
.. autoclass:: pyafs.config.SplineConfig
.. autoclass:: pyafs.config.WhittakerConfig
.. autoclass:: pyafs.config.HampelConfig
.. autoclass:: pyafs.config.SavgolConfig

Results and figures
-------------------

The plotting methods return figures. Use ``xlim=(left, right)`` for wavelength
limits and ``figsize=(width, height)`` for dimensions in inches.
Single-panel methods accept an existing axis through ``ax``.

.. autoclass:: pyafs.AFSResult
   :members:

.. autoclass:: pyafs.AFSDiagnostics
   :members: snr

.. autoclass:: pyafs.AFSComparison
   :members: plot

.. autofunction:: pyafs.plotting.plot_comparison

Legacy interface
----------------

.. autofunction:: pyafs.legacy.afs
