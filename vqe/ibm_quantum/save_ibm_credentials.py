from qiskit_ibm_runtime import QiskitRuntimeService

QiskitRuntimeService.save_account(
    token="PROFESSOR_API_KEY",
    instance="PROFESSOR_INSTANCE_CRN",
    set_as_default=True,
    overwrite=True
)

print("IBM Quantum account saved successfully.")