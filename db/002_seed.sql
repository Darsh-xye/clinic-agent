-- Sample data for local development and tests. All names and numbers are made up.

INSERT INTO clinics (id, name, phone, address, default_lang)
VALUES (1, 'Shanti Family Clinic', '+91 79 0000 0000',
        '12 Lake View Road, Navrangpura, Ahmedabad 380009', 'hinglish');

INSERT INTO doctors (id, clinic_id, name, specialty, fee_inr) VALUES
    (1, 1, 'Dr. Anjali Sharma', 'General Physician', 500),
    (2, 1, 'Dr. Rohan Mehta',   'Pediatrician',      600),
    (3, 1, 'Dr. Priya Iyer',    'Dermatologist',     800);

-- 0 = Monday ... 6 = Sunday
INSERT INTO doctor_schedule (doctor_id, weekday, start_time, end_time) VALUES
    -- Dr. Sharma: Mon-Sat mornings, Mon-Fri evenings
    (1, 0, '10:00', '13:00'), (1, 1, '10:00', '13:00'), (1, 2, '10:00', '13:00'),
    (1, 3, '10:00', '13:00'), (1, 4, '10:00', '13:00'), (1, 5, '10:00', '13:00'),
    (1, 0, '17:00', '20:00'), (1, 1, '17:00', '20:00'), (1, 2, '17:00', '20:00'),
    (1, 3, '17:00', '20:00'), (1, 4, '17:00', '20:00'),
    -- Dr. Mehta: Mon, Wed, Fri, Sat
    (2, 0, '11:00', '14:00'), (2, 2, '11:00', '14:00'),
    (2, 4, '11:00', '14:00'), (2, 5, '16:00', '19:00'),
    -- Dr. Iyer: Tue, Thu evenings
    (3, 1, '16:00', '19:00'), (3, 3, '16:00', '19:00');

INSERT INTO clinic_faq (clinic_id, topic, fact) VALUES
    (1, 'hours',   'Open Monday to Saturday. Mornings 10 AM to 2 PM. Evenings Monday to Friday 4 PM to 8 PM; Saturday evening 4 PM to 7 PM, children''s clinic only. Sunday closed.'),
    (1, 'address', '12 Lake View Road, Navrangpura, Ahmedabad 380009. Near the Navrangpura bus stop.'),
    (1, 'parking', 'Free two-wheeler parking in front. Car parking on the street.'),
    (1, 'payment', 'Cash, UPI and cards accepted.');

-- Keep the id sequences ahead of the fixed ids above.
SELECT setval('clinics_id_seq', (SELECT max(id) FROM clinics));
SELECT setval('doctors_id_seq', (SELECT max(id) FROM doctors));
