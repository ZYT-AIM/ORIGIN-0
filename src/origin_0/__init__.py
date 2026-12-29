def __getattr__(name):
    if name == "Policy":
        from .inference import Policy
        return Policy
    raise AttributeError(name)
