#!/usr/bin/env python3
"""
Test Runner for Simple Line Follower

Comprehensive test runner that executes all unit tests and generates reports.
"""

import unittest
import sys
import os
import time
from io import StringIO
import argparse


def discover_and_run_tests(test_directory='tests', pattern='test_*.py', verbosity=2):
    """
    Discover and run all tests in the specified directory.
    
    Args:
        test_directory: Directory containing test files
        pattern: Pattern to match test files
        verbosity: Test output verbosity level
        
    Returns:
        tuple: (test_result, test_output)
    """
    # Discover tests
    loader = unittest.TestLoader()
    start_dir = test_directory
    suite = loader.discover(start_dir, pattern=pattern)
    
    # Capture test output
    test_output = StringIO()
    
    # Run tests
    runner = unittest.TextTestRunner(
        stream=test_output,
        verbosity=verbosity,
        buffer=True
    )
    
    print(f"Running tests from {test_directory} with pattern {pattern}...")
    start_time = time.time()
    
    result = runner.run(suite)
    
    end_time = time.time()
    duration = end_time - start_time
    
    # Get output
    output = test_output.getvalue()
    
    # Print summary
    print(f"\nTest Summary:")
    print(f"  Tests run: {result.testsRun}")
    print(f"  Failures: {len(result.failures)}")
    print(f"  Errors: {len(result.errors)}")
    print(f"  Skipped: {len(result.skipped) if hasattr(result, 'skipped') else 0}")
    print(f"  Duration: {duration:.2f} seconds")
    print(f"  Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%" if result.testsRun > 0 else "N/A")
    
    return result, output


def run_specific_test_module(module_name, verbosity=2):
    """
    Run tests from a specific module.
    
    Args:
        module_name: Name of the test module (e.g., 'test_line_detector')
        verbosity: Test output verbosity level
        
    Returns:
        tuple: (test_result, test_output)
    """
    # Import the test module
    try:
        test_module = __import__(f'tests.{module_name}', fromlist=[module_name])
    except ImportError as e:
        print(f"Error importing test module {module_name}: {e}")
        return None, None
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(test_module)
    
    # Capture test output
    test_output = StringIO()
    
    # Run tests
    runner = unittest.TextTestRunner(
        stream=test_output,
        verbosity=verbosity,
        buffer=True
    )
    
    print(f"Running tests from module: {module_name}")
    start_time = time.time()
    
    result = runner.run(suite)
    
    end_time = time.time()
    duration = end_time - start_time
    
    # Get output
    output = test_output.getvalue()
    
    # Print summary
    print(f"\nModule {module_name} Test Summary:")
    print(f"  Tests run: {result.testsRun}")
    print(f"  Failures: {len(result.failures)}")
    print(f"  Errors: {len(result.errors)}")
    print(f"  Duration: {duration:.2f} seconds")
    
    return result, output


def generate_test_report(results, output, report_file='test_report.txt'):
    """
    Generate detailed test report.
    
    Args:
        results: Test results object
        output: Test output string
        report_file: Output file for the report
    """
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("SIMPLE LINE FOLLOWER - UNIT TEST REPORT\n")
        f.write("="*80 + "\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Summary
        f.write("TEST SUMMARY:\n")
        f.write(f"  Total Tests: {results.testsRun}\n")
        f.write(f"  Passed: {results.testsRun - len(results.failures) - len(results.errors)}\n")
        f.write(f"  Failed: {len(results.failures)}\n")
        f.write(f"  Errors: {len(results.errors)}\n")
        f.write(f"  Skipped: {len(results.skipped) if hasattr(results, 'skipped') else 0}\n")
        
        success_rate = ((results.testsRun - len(results.failures) - len(results.errors)) / results.testsRun * 100) if results.testsRun > 0 else 0
        f.write(f"  Success Rate: {success_rate:.1f}%\n\n")
        
        # Failures
        if results.failures:
            f.write("FAILURES:\n")
            f.write("-" * 40 + "\n")
            for test, traceback in results.failures:
                f.write(f"Test: {test}\n")
                f.write(f"Traceback:\n{traceback}\n")
                f.write("-" * 40 + "\n")
            f.write("\n")
        
        # Errors
        if results.errors:
            f.write("ERRORS:\n")
            f.write("-" * 40 + "\n")
            for test, traceback in results.errors:
                f.write(f"Test: {test}\n")
                f.write(f"Traceback:\n{traceback}\n")
                f.write("-" * 40 + "\n")
            f.write("\n")
        
        # Full output
        f.write("DETAILED OUTPUT:\n")
        f.write("-" * 40 + "\n")
        f.write(output)
        f.write("\n" + "="*80 + "\n")
    
    print(f"Detailed test report saved to: {report_file}")


def run_coverage_analysis():
    """
    Run test coverage analysis if coverage.py is available.
    """
    try:
        import coverage
        
        print("Running test coverage analysis...")
        
        # Create coverage object
        cov = coverage.Coverage()
        cov.start()
        
        # Run tests
        result, output = discover_and_run_tests(verbosity=1)
        
        # Stop coverage
        cov.stop()
        cov.save()
        
        # Generate coverage report
        print("\nCoverage Report:")
        cov.report()
        
        # Generate HTML coverage report
        cov.html_report(directory='coverage_html')
        print("HTML coverage report generated in 'coverage_html' directory")
        
        return result, output
        
    except ImportError:
        print("Coverage.py not available. Install with: pip install coverage")
        return discover_and_run_tests()


def main():
    """Main test runner function."""
    parser = argparse.ArgumentParser(
        description="Test runner for Simple Line Follower",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_tests.py                    # Run all tests
  python run_tests.py --module test_line_detector  # Run specific module
  python run_tests.py --coverage        # Run with coverage analysis
  python run_tests.py --verbose         # Run with high verbosity
        """
    )
    
    parser.add_argument(
        '--module', '-m',
        type=str,
        help='Run tests from specific module (e.g., test_line_detector)'
    )
    
    parser.add_argument(
        '--coverage', '-c',
        action='store_true',
        help='Run tests with coverage analysis'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Run tests with high verbosity'
    )
    
    parser.add_argument(
        '--report', '-r',
        type=str,
        default='test_report.txt',
        help='Output file for test report (default: test_report.txt)'
    )
    
    parser.add_argument(
        '--pattern', '-p',
        type=str,
        default='test_*.py',
        help='Pattern to match test files (default: test_*.py)'
    )
    
    args = parser.parse_args()
    
    # Set verbosity
    verbosity = 2 if args.verbose else 1
    
    try:
        # Add current directory to Python path
        sys.path.insert(0, os.getcwd())
        
        # Run tests based on arguments
        if args.coverage:
            result, output = run_coverage_analysis()
        elif args.module:
            result, output = run_specific_test_module(args.module, verbosity)
        else:
            result, output = discover_and_run_tests(
                pattern=args.pattern, 
                verbosity=verbosity
            )
        
        if result is None:
            return 1
        
        # Generate report
        generate_test_report(result, output, args.report)
        
        # Print final status
        if result.failures or result.errors:
            print(f"\n❌ Tests FAILED - {len(result.failures)} failures, {len(result.errors)} errors")
            return 1
        else:
            print(f"\n✅ All tests PASSED - {result.testsRun} tests completed successfully")
            return 0
            
    except Exception as e:
        print(f"Error running tests: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())