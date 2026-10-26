from qiskit_ibm_runtime import QiskitRuntimeService


print("=" * 70)
print("IBM QUANTUM CONNECTION TEST")
print("=" * 70)

try:
    service = QiskitRuntimeService()
except Exception as exc:
    print("\nIBM Quantum account is not configured.")
    print("Ask your professor to configure the IBM Quantum account on this machine.")
    print("\nError:")
    print(exc)
    raise SystemExit(1)

print("\nIBM Quantum account loaded successfully.")

print("\nAvailable operational hardware backends:")
print("-" * 70)

backends = service.backends(
    operational=True,
    simulator=False,
)

if not backends:
    print("No operational hardware backends were returned.")
    raise SystemExit(1)

for backend in backends:
    try:
        nqubits = backend.num_qubits
    except Exception:
        nqubits = "unknown"

    print(f"{backend.name:30s}  qubits = {nqubits}")

print("\nConnection test completed successfully.")