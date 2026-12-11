# Компьютерная графика — лабораторная работа № 3

Вариант 3: параллелепипед. Тема: наложение текстур в Vulkan.
Два параллелепипеда изображают подарочные коробки. Для каждой можно выбрать
новогоднюю упаковку: ёлки, снежинки или ёлочные игрушки. Файлы PNG находятся
в каталоге `textures/` и загружаются при запуске с помощью `stb_image`.

Основа — [стартовый проект преподавателя](https://github.com/vladeemerr/vulkan-starter-app)
и [лабораторная № 2](https://github.com/AfaSinitsyn/computer-graphics/tree/lab2-camera-lighting).
Используются C++20, Vulkan, GLFW и Dear ImGui.

## Сборка и запуск на Windows

Запусти PowerShell в корне проекта. Нужны Visual Studio с компонентами C++,
CMake, Git и Vulkan SDK. Сборка третьей лабораторной идёт в отдельный каталог.

Для **Visual Studio 2026** требуется **CMake 4.2 или новее**:

```powershell
cmake --version
glslc --version
cmake --preset msvc2026-debug -A x64 -B build-lab3
```

Для **Visual Studio 2022** команда настройки:

```powershell
cmake --preset msvc-debug -A x64 -B build-lab3
```

Если каталог `build-lab3` ранее настраивался под другую версию Visual Studio,
выполни настройку один раз с `--fresh`, чтобы сбросить сохранённый выбор генератора.
Например, при переходе с 2022 на 2026:

```powershell
cmake --fresh --preset msvc2026-debug -A x64 -B build-lab3
```

После успешной настройки выполни сборку, затем запуск:

```powershell
cmake --build build-lab3 --config Debug --parallel
.\build-lab3\Debug\vulkan-starter-app.exe
```

Запускай программу из корня проекта: здесь находятся каталоги `shaders/`
и `textures/`. CMake компилирует GLSL в SPIR-V автоматически.

Если CMake не может скачать ImGui, а библиотека уже распакована в
`C:/CG/dependencies/imgui-1.92.9`, добавь к команде настройки
`"-DFETCHCONTENT_SOURCE_DIR_IMGUI=C:/CG/dependencies/imgui-1.92.9"`.

## Что показать

1. В разделе **Textures** по очереди выбери рисунок для **Left box** и **Right box**.
   Чтобы сравнить режимы, поставь на обе коробки одну и ту же текстуру.
2. Сними и поставь флажок **Animate right texture**. С выключенным флажком обе
   коробки используют одну выборку на фрагмент. С включённым правая берёт две
   выборки из одного изображения по разным UV, смешивает цвета и меняет оттенок
   во времени. Геометрия для сравнения может оставаться неподвижной.
3. В **Object and material** выбери коробку в списке **Box** и поменяй её положение.
   У коробок общая геометрия и общий буфер параметров, но каждая читает свою
   матрицу по динамическому смещению. Камера и освещение перенесены из ЛР № 2.

## Где искать код

| Файл | Что посмотреть |
| --- | --- |
| `source/lab_scene.hpp` | `makeParallelepiped()`: координаты UV для каждой грани |
| `source/lab_upload.cpp` | `Upload::loadTexture()`: PNG → RGBA → staging → `VkImage` → `VkImageView`; `Upload::copyGeometry()`: копирование вершин и индексов в память устройства |
| `source/application.cpp` | `createDescriptors()`: набор на каждую текстуру; `updateUniforms()`: запись обеих матриц; `render()`: динамическое смещение и push-константы |
| `shaders/parallelepiped.vert` | `uv=inUV`: UV передаются во фрагментный шейдер и интерполируются |
| `shaders/parallelepiped.frag` | `sampleAlbedo()`: одна или две выборки; цвет текстуры используется в модели Блинна — Фонга |

В наборе `set=0` остаются общие параметры сцены и источники света.
В `set=1`, `binding=0` — динамический uniform-буфер моделей. Начало записи
для модели `i` равно `i * model_stride`; шаг выровнен по
`minUniformBufferOffsetAlignment`. В `set=1`, `binding=1` — изображение
текущей текстуры и общий сэмплер. Флаг эффекта и время передаются отдельно через
`vkCmdPushConstants()`.

Реализованы базовое задание и дополнительные пункты 1–2. Карты блеска и свечения
из пункта 3 на оценку 5 в эту версию не входят.
