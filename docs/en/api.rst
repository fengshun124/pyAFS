API reference
=============

Use ``from pyafs import afs`` for one order.
See the :doc:`user-guide` for output columns and the :doc:`migration` guide for 0.2 scripts.

.. autosummary::
   :nosignatures:

   pyafs.afs
   pyafs.alsfs
   pyafs.AFSConfig
   pyafs.AFSResult
   pyafs.AFSDiagnostics
   pyafs.AFSComparison
   pyafs.plotting.plot_comparison
   pyafs.legacy.afs

Offline example
---------------

.. autofunction:: pyafs.datasets.load_example

Fit an order
------------

Pass ``wvl`` and ``flux`` in increasing wavelength order.
The third positional argument, ``flux_err``, gives the measurement uncertainty.
Pass all other arguments by name.
``mode="classic"`` is the default mode; ``mode="enhanced"`` is the experimental enhanced mode.

.. autofunction:: pyafs.afs

Fit with a laboratory reference
-------------------------------

See :doc:`alsfs/index` for a worked example and links to the classic and enhanced modes.

.. autofunction:: pyafs.alsfs

Pass ``lab_flux`` by name. Both methods accept ``config`` and the same
preprocessing and selection options. ALSFS uses laboratory regression, so
leave ``final_smoothing`` at ``"auto"``. For manual resolution, use
``config.resolve(width, algorithm="alsfs")``. Record ``result.algorithm``,
``result.version`` and ``result.config`` alongside the inputs and mask.

Configuration
-------------

Use ``AFSConfig`` to save one set of parameters for several orders.
When you pass ``config``, do not also pass individual algorithm arguments.
``resolve`` sets the radius from the order's wavelength range and records the method used at each stage.

.. autoclass:: pyafs.AFSConfig
   :members: resolve

``LoessConfig`` sets the local sample fraction and polynomial degree.
``SplineConfig`` sets the spline smoothing factor and degree.
``WhittakerConfig`` sets the penalty factor and difference order.

.. autoclass:: pyafs.config.LoessConfig
.. autoclass:: pyafs.config.SplineConfig
.. autoclass:: pyafs.config.WhittakerConfig

``HampelConfig`` controls the spike threshold.
``SavgolConfig`` controls smoothing of the working spectrum.
Both window lengths are in pixels and must be odd integers of at least 3.

.. autoclass:: pyafs.config.HampelConfig
.. autoclass:: pyafs.config.SavgolConfig

Results and figures
-------------------

``plot()`` shows an overview of the fit, and ``plot_process()`` shows individual stages.
Use ``xlim=(left, right)`` for wavelength limits and ``figsize=(width, height)`` for dimensions in inches.
Single-panel methods accept an existing axis through ``ax``.

.. autoclass:: pyafs.AFSResult
   :members:

``diagnostics`` stores intermediate results.
``snr`` is the initial continuum divided by the estimated noise.

.. autoclass:: pyafs.AFSDiagnostics
   :members: snr

Use ``compare`` to compare two fits.
For several fits, pass a dictionary of labels and results to ``plot_comparison`` and set the reference label with ``reference``.

.. autoclass:: pyafs.AFSComparison
   :members: plot

.. autofunction:: pyafs.plotting.plot_comparison

Legacy interface
----------------

This compatibility interface keeps the 0.2 argument names, defaults, and dictionary return values, and delegates numerical work to pyAFS's core modules.
It requires the `legacy` extra (`alphashape` and `shapely`) and, for the default LOESS smoother, a manual `loess` installation reviewed against its license.
See the :doc:`migration` guide for dependency terms and known NumPy warnings.

.. autofunction:: pyafs.legacy.afs
