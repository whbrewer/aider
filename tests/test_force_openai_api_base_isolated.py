import unittest
from unittest.mock import MagicMock, patch

from aider.models import Model


class TestForceOpenAIApiBase(unittest.TestCase):
    @patch("aider.models.litellm.completion")
    def test_force_openai_api_base_isolated(self, mock_completion):
        messages = [{"role": "user", "content": "Hello"}]

        # Test case 1: force_openai_api_base is True and openai_api_base is provided
        custom_api_base = "https://my.custom.api/v1"
        model = Model(
            "claude-sonnet-4-5",
            force_openai_api_base=True,
            openai_api_base=custom_api_base,
        )
        # Model name stays bare (no openai/ prefix) so the proxy gets the right name
        self.assertEqual(model.name, "claude-sonnet-4-5")
        model.send_completion(messages, functions=None, stream=False)
        self.assertEqual(mock_completion.call_args.kwargs["api_base"], custom_api_base)
        self.assertEqual(mock_completion.call_args.kwargs["custom_llm_provider"], "openai")

        mock_completion.reset_mock()

        # Test case 2: force_openai_api_base is False
        model = Model(
            "claude-sonnet-4-5",
            force_openai_api_base=False,
            openai_api_base=custom_api_base,
        )
        self.assertEqual(model.name, "claude-sonnet-4-5")
        model.send_completion(messages, functions=None, stream=False)
        self.assertNotIn("api_base", mock_completion.call_args.kwargs)
        self.assertNotIn("custom_llm_provider", mock_completion.call_args.kwargs)

        mock_completion.reset_mock()

        # Test case 3: force_openai_api_base is True but openai_api_base is None
        model = Model(
            "claude-sonnet-4-5",
            force_openai_api_base=True,
            openai_api_base=None,
        )
        self.assertEqual(model.name, "claude-sonnet-4-5")
        model.send_completion(messages, functions=None, stream=False)
        self.assertNotIn("api_base", mock_completion.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
