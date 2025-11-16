#!/bin/bash
# Test runner script for React Agent

set -e

echo "=================================================="
echo "        React Agent Test Suite Runner            "
echo "=================================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if pytest is installed
if ! command -v pytest &> /dev/null; then
    echo -e "${RED}pytest is not installed. Please install test dependencies:${NC}"
    echo "  pip install -r requirements-dev.txt"
    exit 1
fi

# Function to run tests
run_tests() {
    local test_type=$1
    local pattern=$2

    echo -e "\n${YELLOW}Running ${test_type} tests...${NC}"
    echo "--------------------"

    if pytest $pattern --tb=short -v; then
        echo -e "${GREEN}✓ ${test_type} tests passed${NC}"
        return 0
    else
        echo -e "${RED}✗ ${test_type} tests failed${NC}"
        return 1
    fi
}

# Parse command line arguments
COVERAGE=false
SPECIFIC_TEST=""
VERBOSE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --coverage)
            COVERAGE=true
            shift
            ;;
        --verbose|-v)
            VERBOSE=true
            shift
            ;;
        --test)
            SPECIFIC_TEST="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: ./run_tests.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --coverage    Run tests with coverage report"
            echo "  --verbose     Show verbose output"
            echo "  --test FILE   Run specific test file"
            echo "  --help        Show this help message"
            echo ""
            echo "Examples:"
            echo "  ./run_tests.sh                    Run all tests"
            echo "  ./run_tests.sh --coverage         Run with coverage"
            echo "  ./run_tests.sh --test test_react_agent.py"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Build pytest arguments
PYTEST_ARGS=""
if [ "$VERBOSE" = true ]; then
    PYTEST_ARGS="$PYTEST_ARGS -vv"
fi

# Run specific test or all tests
if [ -n "$SPECIFIC_TEST" ]; then
    echo -e "${YELLOW}Running specific test: ${SPECIFIC_TEST}${NC}"
    if [ "$COVERAGE" = true ]; then
        pytest "$SPECIFIC_TEST" $PYTEST_ARGS --cov=react_agent --cov-report=term-missing --cov-report=html
    else
        pytest "$SPECIFIC_TEST" $PYTEST_ARGS
    fi
else
    # Run all test suites
    FAILED=0

    echo -e "${YELLOW}Running all test suites...${NC}"

    if [ "$COVERAGE" = true ]; then
        echo -e "\n${YELLOW}Running tests with coverage analysis...${NC}"
        pytest test_react_agent.py test_tools_extended.py test_integration.py \
            $PYTEST_ARGS \
            --cov=react_agent \
            --cov-report=term-missing \
            --cov-report=html \
            --cov-fail-under=80

        if [ $? -eq 0 ]; then
            echo -e "\n${GREEN}✓ All tests passed with coverage!${NC}"
            echo -e "${GREEN}Coverage report generated in htmlcov/${NC}"
        else
            echo -e "\n${RED}✗ Tests failed or coverage below threshold${NC}"
            FAILED=1
        fi
    else
        # Run each test file
        run_tests "Unit" "test_react_agent.py" || FAILED=1
        run_tests "Extended Tool" "test_tools_extended.py" || FAILED=1
        run_tests "Integration" "test_integration.py" || FAILED=1
    fi

    echo ""
    echo "=================================================="
    if [ $FAILED -eq 0 ]; then
        echo -e "${GREEN}        All test suites passed!            ${NC}"
    else
        echo -e "${RED}        Some tests failed!                 ${NC}"
    fi
    echo "=================================================="

    exit $FAILED
fi

echo ""
echo "Test run completed."
