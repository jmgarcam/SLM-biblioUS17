# =========================================================
# Extraer:
#
# METHOD URI STATUS_CODE RESP_SIZE
#
# desde TODOS los ficheros:
#
# ./Biblio-US17/clean/
#
# Salida:
# clean_train.txt
#
# =========================================================

import os
import glob

# =========================================================
# DIRECTORIO ENTRADA
# =========================================================

INPUT_DIR = "./Biblio-US17/clean"

# =========================================================
# FICHERO SALIDA
# =========================================================

OUTPUT_FILE = "clean_train.txt"

# =========================================================
# BUSCAR TODOS LOS .cl
# =========================================================

input_files = glob.glob(
    os.path.join(INPUT_DIR, "*.cl")
)

input_files.sort()

print(f"Ficheros encontrados: {len(input_files)}")

# =========================================================
# PROCESAMIENTO
# =========================================================

total_lines = 0

with open(OUTPUT_FILE, "w", encoding="utf-8") as fout:

    for input_file in input_files:

        print(f"Procesando: {input_file}")

        with open(input_file, "r", encoding="utf-8") as fin:

            for line in fin:

                line = line.strip()

                if not line:
                    continue

                # Separado por TAB
                parts = line.split("\t")

                # Formato esperado:
                #
                # [ID] METHOD URI PROTOCOL STATUS SIZE
                #
                # 0      1      2      3        4      5

                if len(parts) < 6:
                    continue

                method = parts[1]
                uri = parts[2]
                status_code = parts[4]
                resp_size = parts[5]

                # Línea final
                output_line = (
                    f"{method} "
                    f"{uri} "
                    f"{status_code} "
                    f"{resp_size}"
                )

                fout.write(output_line + "\n")

                total_lines += 1

print()
print("===================================")
print("Fichero generado correctamente")
print(f"Salida: {OUTPUT_FILE}")
print(f"Total líneas: {total_lines}")
print("===================================")