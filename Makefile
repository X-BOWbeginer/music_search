PORT ?= 8080
HOST_ONLY := image download package release e2e
DEV_ONLY := build clean test benchmark prepare

.PHONY: help serve $(HOST_ONLY) $(DEV_ONLY)
help:
	@echo "Run make <target> in the matching environment."
	@echo "Host           $(HOST_ONLY)"
	@echo "Dev Container  $(DEV_ONLY)"
	@echo "Both           serve help"

ifeq ($(MUSIC_SEARCH_DEV_CONTAINER),1)
.DEFAULT_GOAL := build

$(HOST_ONLY):
	$(error Run 'make $@' on the host)

build:
	cmake --preset dev
	cmake --build --preset dev

clean:
	@test ! -f build/docker/build.ninja || cmake --build --preset dev --target clean

test: build
	ctest --preset dev

benchmark:
	cmake --preset dev
	cmake --build --preset dev --target music_search
	music_search benchmark --output build/rankings.csv

prepare:
	cmake --preset dev
	cmake --build --preset dev --target music_search_prepare
	music_search_prepare local/research/shs/corpus

web/node_modules/.package-lock.json: web/package.json web/package-lock.json
	cd web && npm ci --no-fund --no-audit

web/dist/index.html: web/node_modules/.package-lock.json web/index.html web/tsconfig.json $(wildcard web/src/* web/public/*)
	cd web && npm run build

serve: web/dist/index.html
	cmake --preset dev
	cmake --build --preset dev --target music_search_server
	music_search_server --host 0.0.0.0 --port $(PORT)

else
$(DEV_ONLY):
	$(error Run 'make $@' in the Dev Container)

image:
	docker compose build dev

download package:
	@docker run --rm --user "$$(id -u):$$(id -g)" -v "$$PWD:/workspace" \
	  --entrypoint cmake music_search:dev -DACTION=$@ -P cmake/Data.cmake

serve:
	@docker compose run --rm --user "$$(id -u):$$(id -g)" -e HOME=/tmp -e SPDLOG_LEVEL \
	  -p "127.0.0.1:$(PORT):8080" dev make serve

release:
	docker build $(if $(CUDA_ARCHITECTURES),--build-arg CUDA_ARCHITECTURES) -t music_search:local .

e2e:
	docker run --rm --init --ipc=host --network=host --user "$$(id -u):$$(id -g)" \
	  -e HOME=/tmp -e BASE_URL=http://127.0.0.1:$(PORT) -v "$$PWD/web:/web:ro" -w /web \
	  mcr.microsoft.com/playwright:v1.56.1-noble npm test -- --output=/tmp/test-results
endif
