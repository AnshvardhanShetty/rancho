.DEFAULT_GOAL := demo
PYTHON ?= python3
.PHONY: demo demo-serving test-demo test-simulator

build/rancho: hbf_simulator/write_controller.hpp hbf_simulator/policy_connection.hpp hbf_simulator/alphaevolve/policy_api.hpp
build/rancho build/hbm_only_readable_prefix: hbf_simulator/simulation_io.hpp
build/%: hbf_simulator/%.cpp hbf_simulator/cache.hpp
	@mkdir -p build
	$(CXX) -O2 -std=c++17 $< -o $@

demo: build/rancho build/hbm_only_readable_prefix
	$(PYTHON) -m hbf_simulator.examples.demo

demo-serving: build/rancho build/hbm_only_readable_prefix
	$(PYTHON) -m hbf_simulator.examples.serving_replay

test-demo: build/rancho build/hbm_only_readable_prefix
	$(PYTHON) -m unittest discover -s hbf_simulator/tests -p 'test_serving_replay.py'

test-simulator: build/rancho build/hbm_only_readable_prefix
	$(PYTHON) hbf_simulator/tests/simulator_regression.py

.PHONY: demo-alphaevolve test-alphaevolve
demo-alphaevolve: build/rancho build/hbm_only_readable_prefix
	$(PYTHON) -m hbf_simulator.alphaevolve.evaluate --compare --full

test-alphaevolve: build/rancho build/hbm_only_readable_prefix
	$(PYTHON) -m hbf_simulator.alphaevolve.evaluate --check

.PHONY: serving-controller
serving-controller: hbf_serving/benchmark/controller.so
hbf_serving/benchmark/controller.so: hbf_serving/benchmark/controller.cpp hbf_simulator/rancho.cpp hbf_simulator/cache.hpp hbf_simulator/write_controller.hpp hbf_simulator/simulation_io.hpp hbf_simulator/policy_connection.hpp hbf_simulator/alphaevolve/policy_api.hpp
	$(CXX) -O2 -std=c++17 -fPIC -shared $< -o $@
