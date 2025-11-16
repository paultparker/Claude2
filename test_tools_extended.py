"""
Extended test suite for individual tools with comprehensive coverage.

This module provides more detailed testing for each tool including
boundary conditions, error scenarios, and data validation.
"""

import pytest
from react_agent import search_web, calculate, get_current_weather


# =============================================================================
# Calculate Tool - Comprehensive Tests
# =============================================================================

class TestCalculateComprehensive:
    """Comprehensive tests for the calculate tool."""

    # Basic Operations
    class TestBasicOperations:
        """Test basic mathematical operations."""

        def test_integer_addition(self):
            result = calculate.invoke({"expression": "1 + 1"})
            assert "2" in result
            assert "Error" not in result

        def test_integer_subtraction(self):
            result = calculate.invoke({"expression": "100 - 50"})
            assert "50" in result

        def test_integer_multiplication(self):
            result = calculate.invoke({"expression": "12 * 12"})
            assert "144" in result

        def test_integer_division(self):
            result = calculate.invoke({"expression": "144 / 12"})
            assert "12" in result

        def test_floor_division(self):
            result = calculate.invoke({"expression": "17 // 5"})
            assert "3" in result

        def test_power_operation(self):
            result = calculate.invoke({"expression": "2 ** 8"})
            assert "256" in result

        def test_modulo_operation(self):
            result = calculate.invoke({"expression": "25 % 7"})
            assert "4" in result

    # Floating Point Operations
    class TestFloatingPoint:
        """Test floating point calculations."""

        def test_float_addition(self):
            result = calculate.invoke({"expression": "1.5 + 2.5"})
            assert "4" in result

        def test_float_multiplication(self):
            result = calculate.invoke({"expression": "2.5 * 4"})
            assert "10" in result

        def test_float_division(self):
            result = calculate.invoke({"expression": "10.0 / 3"})
            assert "3.33" in result

        def test_scientific_notation(self):
            result = calculate.invoke({"expression": "1e3 + 2e2"})
            assert "1200" in result

        def test_very_small_float(self):
            result = calculate.invoke({"expression": "0.000001 + 0.000002"})
            assert "3e-06" in result or "0.000003" in result

    # Complex Expressions
    class TestComplexExpressions:
        """Test complex mathematical expressions."""

        def test_multiple_operators(self):
            result = calculate.invoke({"expression": "2 + 3 * 4 - 5"})
            assert "9" in result

        def test_nested_parentheses(self):
            result = calculate.invoke({"expression": "((2 + 3) * (4 - 1))"})
            assert "15" in result

        def test_mixed_operations(self):
            result = calculate.invoke({"expression": "10 + 20 * 3 / 2 - 5"})
            assert "35" in result

        def test_chained_exponentiation(self):
            result = calculate.invoke({"expression": "2 ** 2 ** 3"})
            assert "256" in result  # Right-to-left evaluation

        def test_combination_all_operators(self):
            result = calculate.invoke({"expression": "(10 + 5) * 2 ** 2 - 100 // 3 + 7 % 4"})
            # (15) * 4 - 33 + 3 = 60 - 33 + 3 = 30
            assert "30" in result

    # Edge Cases
    class TestEdgeCases:
        """Test edge cases and boundary conditions."""

        def test_zero_operations(self):
            result = calculate.invoke({"expression": "0 + 0"})
            assert "0" in result

        def test_negative_result(self):
            result = calculate.invoke({"expression": "5 - 10"})
            assert "-5" in result

        def test_multiply_by_zero(self):
            result = calculate.invoke({"expression": "999 * 0"})
            assert "0" in result

        def test_divide_by_one(self):
            result = calculate.invoke({"expression": "42 / 1"})
            assert "42" in result

        def test_power_of_zero(self):
            result = calculate.invoke({"expression": "10 ** 0"})
            assert "1" in result

        def test_zero_power_of_number(self):
            result = calculate.invoke({"expression": "0 ** 5"})
            assert "0" in result

        def test_large_numbers(self):
            result = calculate.invoke({"expression": "999999999 * 999999999"})
            assert "Error" not in result

        def test_very_small_result(self):
            result = calculate.invoke({"expression": "1 / 1000000"})
            assert "Error" not in result

    # Error Handling
    class TestErrorHandling:
        """Test error scenarios."""

        def test_syntax_error(self):
            result = calculate.invoke({"expression": "2 ++ 2"})
            assert "Error" in result

        def test_invalid_operator(self):
            result = calculate.invoke({"expression": "2 & 2"})
            # Bitwise AND should work actually
            assert "Error" not in result

        def test_unclosed_parenthesis(self):
            result = calculate.invoke({"expression": "(2 + 3"})
            assert "Error" in result

        def test_empty_parentheses(self):
            result = calculate.invoke({"expression": "() + 2"})
            assert "Error" in result

        def test_division_by_zero(self):
            result = calculate.invoke({"expression": "1 / 0"})
            # Should either error or return inf
            assert "Error" in result or "inf" in result.lower()

        def test_invalid_characters(self):
            result = calculate.invoke({"expression": "abc + 123"})
            assert "Error" in result

        def test_only_whitespace(self):
            result = calculate.invoke({"expression": "   "})
            assert "Error" in result

        def test_special_characters(self):
            result = calculate.invoke({"expression": "2 @ 3"})
            assert "Error" in result

    # Security Tests
    class TestSecurity:
        """Test security measures."""

        def test_no_import_access(self):
            result = calculate.invoke({"expression": "__import__('os')"})
            assert "Error" in result

        def test_no_open_function(self):
            result = calculate.invoke({"expression": "open('test.txt')"})
            assert "Error" in result

        def test_no_eval_function(self):
            result = calculate.invoke({"expression": "eval('2+2')"})
            assert "Error" in result

        def test_no_exec_function(self):
            result = calculate.invoke({"expression": "exec('x=1')"})
            assert "Error" in result

        def test_no_globals_access(self):
            result = calculate.invoke({"expression": "globals()"})
            assert "Error" in result

        def test_no_locals_access(self):
            result = calculate.invoke({"expression": "locals()"})
            assert "Error" in result


# =============================================================================
# Search Web Tool - Comprehensive Tests
# =============================================================================

class TestSearchWebComprehensive:
    """Comprehensive tests for the search_web tool."""

    class TestResponseFormat:
        """Test response format consistency."""

        def test_response_starts_with_search_results(self):
            result = search_web.invoke({"query": "test"})
            assert result.startswith("Search results for")

        def test_response_contains_query(self):
            query = "unique_test_query_123"
            result = search_web.invoke({"query": query})
            assert query in result

        def test_response_mentions_findings(self):
            result = search_web.invoke({"query": "anything"})
            assert "Found" in result or "findings" in result

    class TestVariousQueries:
        """Test with different types of queries."""

        def test_single_word_query(self):
            result = search_web.invoke({"query": "Python"})
            assert "Python" in result

        def test_multi_word_query(self):
            query = "machine learning algorithms"
            result = search_web.invoke({"query": query})
            assert query in result

        def test_question_query(self):
            query = "How does photosynthesis work?"
            result = search_web.invoke({"query": query})
            assert query in result

        def test_technical_query(self):
            query = "React useEffect hook documentation"
            result = search_web.invoke({"query": query})
            assert query in result

        def test_numeric_query(self):
            query = "2024 election results"
            result = search_web.invoke({"query": query})
            assert query in result

    class TestSpecialInputs:
        """Test special input scenarios."""

        def test_very_long_query(self):
            query = "test " * 50
            result = search_web.invoke({"query": query})
            assert isinstance(result, str)

        def test_special_characters(self):
            query = "C++ programming"
            result = search_web.invoke({"query": query})
            assert "C++" in result

        def test_url_in_query(self):
            query = "https://example.com documentation"
            result = search_web.invoke({"query": query})
            assert "example.com" in result

        def test_code_snippet_query(self):
            query = "def foo(): pass"
            result = search_web.invoke({"query": query})
            assert "def foo(): pass" in result


# =============================================================================
# Weather Tool - Comprehensive Tests
# =============================================================================

class TestWeatherComprehensive:
    """Comprehensive tests for the get_current_weather tool."""

    class TestResponseFormat:
        """Test response format consistency."""

        def test_response_starts_with_weather(self):
            result = get_current_weather.invoke({"location": "Test"})
            assert "Weather" in result

        def test_response_contains_location(self):
            location = "Specific Location 123"
            result = get_current_weather.invoke({"location": location})
            assert location in result

        def test_response_contains_temperature(self):
            result = get_current_weather.invoke({"location": "Anywhere"})
            assert "°" in result

        def test_response_contains_fahrenheit(self):
            result = get_current_weather.invoke({"location": "Anywhere"})
            assert "°F" in result

        def test_response_contains_celsius(self):
            result = get_current_weather.invoke({"location": "Anywhere"})
            assert "°C" in result

    class TestVariousLocations:
        """Test with different location formats."""

        def test_city_only(self):
            result = get_current_weather.invoke({"location": "Paris"})
            assert "Paris" in result

        def test_city_and_state(self):
            result = get_current_weather.invoke({"location": "Austin, TX"})
            assert "Austin, TX" in result

        def test_city_and_country(self):
            result = get_current_weather.invoke({"location": "Berlin, Germany"})
            assert "Berlin, Germany" in result

        def test_full_address(self):
            location = "1600 Pennsylvania Avenue, Washington DC"
            result = get_current_weather.invoke({"location": location})
            assert location in result

        def test_zip_code(self):
            result = get_current_weather.invoke({"location": "90210"})
            assert "90210" in result

    class TestEdgeCases:
        """Test edge cases for weather tool."""

        def test_unicode_location(self):
            location = "東京"
            result = get_current_weather.invoke({"location": location})
            assert location in result

        def test_location_with_numbers(self):
            location = "Area 51"
            result = get_current_weather.invoke({"location": location})
            assert location in result

        def test_hyphenated_location(self):
            location = "Winston-Salem"
            result = get_current_weather.invoke({"location": location})
            assert location in result


# =============================================================================
# Cross-Tool Tests
# =============================================================================

class TestCrossToolConsistency:
    """Test consistency across tools."""

    def test_all_tools_return_strings(self):
        """Verify all tools return string types."""
        results = [
            search_web.invoke({"query": "test"}),
            calculate.invoke({"expression": "1+1"}),
            get_current_weather.invoke({"location": "NYC"}),
        ]
        for result in results:
            assert isinstance(result, str)

    def test_all_tools_handle_empty_strings(self):
        """Verify all tools handle empty string inputs."""
        results = [
            search_web.invoke({"query": ""}),
            calculate.invoke({"expression": ""}),
            get_current_weather.invoke({"location": ""}),
        ]
        for result in results:
            assert isinstance(result, str)
            assert len(result) > 0

    def test_all_tools_are_deterministic(self):
        """Verify tools produce consistent results."""
        # Run each tool twice with same input
        search_result1 = search_web.invoke({"query": "test"})
        search_result2 = search_web.invoke({"query": "test"})
        assert search_result1 == search_result2

        calc_result1 = calculate.invoke({"expression": "2+2"})
        calc_result2 = calculate.invoke({"expression": "2+2"})
        assert calc_result1 == calc_result2

        weather_result1 = get_current_weather.invoke({"location": "NYC"})
        weather_result2 = get_current_weather.invoke({"location": "NYC"})
        assert weather_result1 == weather_result2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
