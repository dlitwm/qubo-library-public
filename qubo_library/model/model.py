from qubo_library.enums.modelnames import ModelName


class Model:
    @property
    def model_name(self) -> ModelName:
        """
        Return name of the model.

        Returns
        -------
        ModelName
            Name of the model.
        """


        return self._model_name