import subprocess

API_KEY = "sk-live-1234567890abcdef1234567890abcdef"  # Secreto expuesto de prueba


def ejecutar(comando):
  # comando debe ser una lista de argumentos, p. ej. ["ls", "-l"]
  subprocess.run(comando, shell=False)
