"""Install the Rust Engine 2 search kernel, or use the existing Numba kernel."""

from midx_eng2_anafast import install as install_numba


def install(E):
    try:
        from eng2_ana import prepare, search_shift_pre2, thread_count
    except (ImportError, OSError) as exc:
        install_numba(E)
        reason = " ".join(str(exc).splitlines())
        print(f"ENG2 analog kernel: numba fallback ({reason})", flush=True)
        return
    install_numba(E, kernel=search_shift_pre2, prepare=prepare)
    print(f"ENG2 analog rust kernel installed (threads={thread_count()})", flush=True)


if __name__ == "__main__":
    import os
    import runpy
    import sys

    sys.path.insert(0, sys.argv[1])
    import casmi_engine

    install(casmi_engine)
    real = os.environ["ENG2_REAL"]
    sys.argv = [real, *sys.argv[1:]]
    runpy.run_path(real, run_name="__main__")
