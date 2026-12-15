"""DelphiRF comparator strategies.

Naive DelphiRF fits one DelphiRF model per location and per lag; Global DelphiRF
fits one model over all locations and lags, with location indicators. Neither is
part of the primary RevRoute--DelphiRF method.
"""

COMPARATOR_DELPHIRF_METHODS = {
    "naive_delphirf": "Naive DelphiRF",
    "global_delphirf": "Global DelphiRF",
}

__all__ = ["COMPARATOR_DELPHIRF_METHODS"]
