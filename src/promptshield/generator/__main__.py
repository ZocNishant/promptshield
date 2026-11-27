from .run import main

if __name__ == "__main__":  # workers are spawned: they import this module and must not run the generator
    raise SystemExit(main())
