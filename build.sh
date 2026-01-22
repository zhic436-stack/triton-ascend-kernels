#! /bin/bash
# Copyright © 2025 Huawei Technologies Co., Ltd.

PROJECT_DIR=$(dirname "$0")
cd "${PROJECT_DIR}"

CI_MODE=false

function init_env()
{
    # Setup CANN environment
    if [[ -z "${ASCEND_HOME_PATH}" ]]; then
        echo "ASCEND_HOME_PATH is not set, try to source from default path."
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    fi

    # Install dependencies
    pip install -e .'[dev]'

    # In CI mode, use specific version of bishengir
    if [[ "${CI_MODE}" == true ]]; then
        export PATH=/usr/local/Ascend/8.5.0/compiler/bishengir/bin:$PATH
    fi
}

function build_package()
{
    pip install build
    python3 -m build
}

function run_tests()
{
    if [[ "${CI_MODE}" == true ]]; then
        python3.10 -m pytest -n 16 --dist loadgroup --durations=100
    else
        pytest -n 16 --dist loadgroup --durations=100
    fi
}

function clean_up()
{
    rm -rf dist/
    rm -rf build/
    rm -rf triton_ascend_kernels.egg-info/
}

function show_usage()
{
    echo "Usage: $0 <command> [-ci]"
    echo ""
    echo "Options:"
    echo "  -ci      CI mode: uninstall triton_ascend if installed during init"
    echo ""
    echo "Commands:"
    echo "  build    Initialize environment, clean up, and build package"
    echo "  test     Initialize environment and run tests"
    echo ""
}

function do_build()
{
    clean_up
    build_package
}

function do_test()
{
    init_env
    run_tests
}

function main()
{
    if [[ $# -eq 0 ]]; then
        show_usage
        exit 1
    fi

    # Parse command
    local cmd="$1"
    shift

    # Parse optional flags
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -ci)
                CI_MODE=true
                shift
                ;;
            *)
                echo "Error: Unknown option '$1'"
                show_usage
                exit 1
                ;;
        esac
    done

    case "${cmd}" in
        build)
            do_build
            ;;
        test)
            do_test
            ;;
        *)
            echo "Error: Unknown command '${cmd}'"
            show_usage
            exit 1
            ;;
    esac
}

main "$@"
