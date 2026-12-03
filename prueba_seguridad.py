import subprocess

API_KEY = "sk-live-1234567890abcdef1234567890abcdef"  # Secreto expuesto de prueba


def ejecutar(comando):
  subprocess.call(comando, shell=True)  # Riesgo de inyección de comandos
