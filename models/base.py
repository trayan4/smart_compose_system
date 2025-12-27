class BaseSmartComposeModel:
    def generate(self, context: str, max_new_tokens: int = 3):
        """
        Returns:
            text (str): generated continuation
            confidence (float): confidence score in [0, 1]
        """
        supports_token_count = False
        def generate(self, context, max_new_tokens=3):
            raise NotImplementedError
