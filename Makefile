.DEFAULT_GOAL := build

DEV_TARGETS := build clean test shell run index search benchmark encode prepare pack train
WEB_FILES := web/package.json web/package-lock.json web/index.html web/tsconfig.json $(wildcard web/src/* web/public/*)
PORT ?= 8080
COMPOSE := docker compose -p music_search_cli
RUN := $(COMPOSE) run --rm --user "$$(id -u):$$(id -g)"
.PHONY: $(DEV_TARGETS) help serve web package download

help:
	@echo "make [build|clean|test|shell|index|search|benchmark|encode|prepare|pack|train|web|serve|package|download]"
	@echo "Pass tool options with ARGS='...' or run any command with make run CMD='...'."
	@echo "Host targets: image, release, e2e (requires a running server)."

web: web/dist/index.html

ifeq ($(MUSIC_SEARCH_DEV_CONTAINER),1)
package download:
	cmake -DACTION=$@ -P cmake/Data.cmake

build:
	cmake --preset dev
	cmake --build --preset dev $(BUILD_ARGS)

clean:
	@test ! -f build/docker/build.ninja || cmake --build build/docker --target clean

test: build
	ctest --preset dev $(ARGS)

index: build
	music_search build $(ARGS)

search benchmark: build
	music_search $@ $(ARGS)

prepare:
	cmake --preset dev -DMUSIC_SEARCH_PREPARE_SHS=ON
	cmake --build --preset dev --target music_search_prepare
	music_search_prepare local/research/shs/corpus

encode train pack: build
	music_search_$@ $(ARGS)

web/dist/index.html: $(WEB_FILES)
	cd web && npm ci --no-fund --no-audit && npm run build

serve: build web
	music_search_server --host 0.0.0.0 $(ARGS)

shell:
	bash

run:
	$(or $(CMD),music_search --help)

else
package download:
	@docker run --rm --user "$$(id -u):$$(id -g)" -e DATA_URL -v "$$PWD:/workspace" \
	  --entrypoint cmake music_search:dev -DACTION=$@ -P cmake/Data.cmake

$(DEV_TARGETS):
	@$(RUN) -e ARGS -e BUILD_ARGS -e CMD -e SPDLOG_LEVEL dev make $@

web/dist/index.html: $(WEB_FILES)
	@$(RUN) web sh -c 'npm ci --no-fund --no-audit && npm run build'

serve: web
	@$(RUN) -p "127.0.0.1:$(PORT):8080" -e ARGS -e BUILD_ARGS -e SPDLOG_LEVEL dev make serve

.PHONY: image release e2e
image:
	docker compose build dev

release:
	docker build $(if $(CUDA_ARCHITECTURES),--build-arg CUDA_ARCHITECTURES) -t music_search:local .

e2e:
	docker run --rm --init --ipc=host --network=host --user "$$(id -u):$$(id -g)" \
	  -e HOME=/tmp -e BASE_URL=http://127.0.0.1:$(PORT) -v "$$PWD/web:/web" -w /web \
	  mcr.microsoft.com/playwright:v1.56.1-noble sh -c 'npm ci --no-audit --no-fund && npm test'
endif
